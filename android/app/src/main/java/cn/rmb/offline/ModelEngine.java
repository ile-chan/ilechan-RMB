package cn.rmb.offline;

import ai.onnxruntime.*;
import android.content.Context;
import android.graphics.Bitmap;
import java.nio.*;
import java.security.MessageDigest;
import java.util.*;
import org.json.*;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;

final class ModelEngine implements AutoCloseable {
  private final Context ctx;
  private final OrtEnvironment env = OrtEnvironment.getEnvironment();
  private OrtSession features, version;
  JSONObject config;
  String loadStatus = "尚未配置模型，当前可以拍摄和检查质量，暂无法鉴别";

  ModelEngine(Context context) {
    ctx = context;
    try {
      config =
          new JSONObject(new String(asset("bundle.json"), java.nio.charset.StandardCharsets.UTF_8));
      if (config.getInt("schema_version") != 1) throw new Exception("模型格式不兼容");
      JSONObject hashes = config.getJSONObject("checksums");
      Iterator<String> keys = hashes.keys();
      while (keys.hasNext()) {
        String key = keys.next();
        if (!sha(asset(key)).equals(hashes.getString(key))) throw new Exception("模型资源校验失败");
      }
      validateResources(hashes);
      try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
        options.setIntraOpNumThreads(2);
        features = env.createSession(asset(config.getString("feature_onnx")), options);
        if (config.has("version_onnx"))
          version = env.createSession(asset(config.getString("version_onnx")), options);
      }
      loadStatus = "开发模型已加载，真实性能力尚待验证";
    } catch (Exception e) {
      close();
      config = null;
    }
  }

  private void validateResources(JSONObject hashes) throws Exception {
    if (!hashes.has(config.getString("feature_onnx"))
        || (config.has("version_onnx") && !hashes.has(config.getString("version_onnx"))))
      throw new Exception("缺少模型校验记录");
    int size = config.getInt("input_size");
    double quantile = config.getDouble("score_quantile");
    if ((size != 224 && size != 384) || !Double.isFinite(quantile) || quantile < 0 || quantile > 1)
      throw new Exception("模型参数无效");
    JSONObject banks = config.getJSONObject("banks");
    Iterator<String> names = banks.keys();
    while (names.hasNext()) {
      JSONObject bank = banks.getJSONObject(names.next());
      double threshold = bank.getDouble("threshold");
      if (!hashes.has(bank.getString("file"))
          || !hashes.has(bank.getString("template"))
          || !Double.isFinite(threshold)
          || threshold <= 0) throw new Exception("参考库参数或校验记录无效");
    }
  }

  private byte[] asset(String file) throws Exception {
    if (file.contains("/") || file.contains("\\") || file.contains(".."))
      throw new Exception("非法资源名");
    try (java.io.InputStream in = ctx.getAssets().open("models/" + file);
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream()) {
      byte[] buf = new byte[65536];
      int n;
      while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
      return out.toByteArray();
    }
  }

  private static String sha(byte[] bytes) throws Exception {
    StringBuilder s = new StringBuilder();
    for (byte b : MessageDigest.getInstance("SHA-256").digest(bytes))
      s.append(String.format(Locale.ROOT, "%02x", b & 255));
    return s.toString();
  }

  boolean ready() {
    return features != null && config != null;
  }

  String recognize(Mat image) throws Exception {
    if (version == null) return null;
    try (OnnxTensor t =
            OnnxTensor.createTensor(
                env, FloatBuffer.wrap(NoteVision.input(image, 224)), new long[] {1, 3, 224, 224});
        OrtSession.Result r = version.run(Collections.singletonMap("image", t))) {
      float[] logits = ((float[][]) r.get(0).getValue())[0];
      int best = 0;
      for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      double sum = 0;
      for (float x : logits) sum += Math.exp(x - logits[best]);
      if (1 / sum < config.optDouble("version_confidence_min", .8)) return null;
      return config.getJSONArray("versions").getString(best);
    }
  }

  static final class Analysis {
    enum Kind { CLEAR, DIFFERENCE, QUALITY, UNAVAILABLE }
    final Kind kind;
    String status;
    Bitmap heatmap;

    Analysis(Kind k, String s, Bitmap b) {
      kind = k;
      status = s;
      heatmap = b;
    }
  }

  Analysis analyze(Mat rgb, String year, String region) throws Exception {
    if (!ready()) return new Analysis(Analysis.Kind.UNAVAILABLE, "本地检查资源未能加载，请重新打开应用后重试。", null);
    String q = NoteVision.quality(rgb, config.optJSONObject("quality"));
    if (q != null) return new Analysis(Analysis.Kind.QUALITY, q, null);
    String key = year + "_" + region;
    JSONObject banks = config.getJSONObject("banks");
    if (!banks.has(key)) return new Analysis(Analysis.Kind.UNAVAILABLE, "当前版本与区域没有参考资源", null);
    JSONObject bank = banks.getJSONObject(key);
    int size = config.getInt("input_size"),
        count = bank.getInt("count"),
        dim = bank.getInt("dimension");
    byte[] bytes = asset(bank.getString("file"));
    if (bytes.length != count * dim * 4 || count <= 0 || count > 10000 || dim != 72)
      throw new Exception("参考库尺寸错误");
    float[] refs = new float[count * dim];
    ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(refs);
    byte[] templateBytes = asset(bank.getString("template"));
    Bitmap tb =
        android.graphics.BitmapFactory.decodeByteArray(templateBytes, 0, templateBytes.length);
    if (tb == null) throw new Exception("区域模板无法读取");
    Mat template = NoteVision.rgb(tb);
    tb.recycle();
    Mat aligned = null;
    try {
      aligned = NoteVision.align(rgb, template, size);
      float[][][] f;
      try (OnnxTensor t =
              OnnxTensor.createTensor(
                  env,
                  FloatBuffer.wrap(NoteVision.input(aligned, size)),
                  new long[] {1, 3, size, size});
          OrtSession.Result r = features.run(Collections.singletonMap("image", t))) {
        f = ((float[][][][]) r.get(0).getValue())[0];
      }
      int h = f[0].length, w = f[0][0].length;
      if (f.length != dim) throw new Exception("模型输出维度错误");
      float[] distances = nearest(f, refs, count, dim, h, w);
      float[] sorted = distances.clone();
      Arrays.sort(sorted);
      double pos = config.optDouble("score_quantile", .99) * (sorted.length - 1);
      int lo = (int) pos;
      double score =
          sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (pos - lo);
      double threshold = bank.getDouble("threshold");
      Mat heat = new Mat(h, w, CvType.CV_8U);
      byte[] values = new byte[distances.length];
      for (int i = 0; i < values.length; i++)
        values[i] =
            (byte) Math.min(255, Math.round(distances[i] / Math.max(threshold, 1e-6) * 180));
      heat.put(0, 0, values);
      Mat color = new Mat(), overlay = new Mat();
      Imgproc.applyColorMap(heat, color, Imgproc.COLORMAP_JET);
      Imgproc.cvtColor(color, color, Imgproc.COLOR_BGR2RGB);
      Imgproc.resize(color, color, new Size(size, size));
      Core.addWeighted(aligned, .6, color, .4, 0, overlay);
      Bitmap image = NoteVision.bitmap(overlay);
      heat.release();
      color.release();
      overlay.release();
      return new Analysis(
          score >= threshold ? Analysis.Kind.DIFFERENCE : Analysis.Kind.CLEAR,
          (score >= threshold ? "检测到可疑差异，请进一步人工复核" : "本次检查未发现明显异常")
              + "\n仅检查"
              + year
              + "版正面"
              + (region.equals("collar") ? "衣领" : "国徽")
              + "区域。开发模型；本结果不确认纸币真伪。",
          image);
    } finally {
      template.release();
      if (aligned != null) aligned.release();
    }
  }

  private static float[] nearest(float[][][] f, float[] refs, int count, int dim, int h, int w) {
    // Native matrix multiplication, 128 query positions at a time. No full spatial-bank matrix.
    Mat bank = new Mat(count, dim, CvType.CV_32F),
        square = new Mat(),
        bankNorm = new Mat(),
        bankNormT = null;
    float[] output = new float[h * w];
    try {
      bank.put(0, 0, refs);
      Core.multiply(bank, bank, square);
      Core.reduce(square, bankNorm, 1, Core.REDUCE_SUM, CvType.CV_32F);
      bankNormT = bankNorm.t();
      for (int start = 0; start < output.length; start += 128) {
        int n = Math.min(128, output.length - start);
        float[] data = new float[n * dim];
        for (int i = 0; i < n; i++) {
          int at = start + i;
          for (int c = 0; c < dim; c++) data[i * dim + c] = f[c][at / w][at % w];
        }
        Mat q = new Mat(n, dim, CvType.CV_32F),
            qSquared = new Mat(),
            qNorm = new Mat(),
            dist = new Mat(),
            empty = new Mat(),
            a = new Mat(),
            b = new Mat(),
            best = new Mat();
        try {
          q.put(0, 0, data);
          Core.multiply(q, q, qSquared);
          Core.reduce(qSquared, qNorm, 1, Core.REDUCE_SUM, CvType.CV_32F);
          Core.gemm(q, bank, -2, empty, 0, dist, Core.GEMM_2_T);
          Core.repeat(qNorm, 1, count, a);
          Core.repeat(bankNormT, n, 1, b);
          Core.add(dist, a, dist);
          Core.add(dist, b, dist);
          Core.max(dist, new Scalar(0), dist);
          Core.reduce(dist, best, 1, Core.REDUCE_MIN, CvType.CV_32F);
          Core.sqrt(best, best);
          float[] values = new float[n];
          best.get(0, 0, values);
          System.arraycopy(values, 0, output, start, n);
        } finally {
          for (Mat m : Arrays.asList(q, qSquared, qNorm, dist, empty, a, b, best)) m.release();
        }
      }
      return output;
    } finally {
      bank.release();
      square.release();
      bankNorm.release();
      if (bankNormT != null) bankNormT.release();
    }
  }

  public void close() {
    try {
      if (features != null) features.close();
      if (version != null) version.close();
    } catch (Exception ignored) {
    }
    features = null;
    version = null;
  }
}
