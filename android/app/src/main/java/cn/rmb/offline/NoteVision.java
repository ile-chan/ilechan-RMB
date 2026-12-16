package cn.rmb.offline;

import android.graphics.Bitmap;
import java.util.*;
import org.opencv.android.Utils;
import org.opencv.calib3d.Calib3d;
import org.opencv.core.*;
import org.opencv.features2d.*;
import org.opencv.imgproc.Imgproc;

/** CPU OpenCV preprocessing. Thresholds are development values awaiting real data. */
final class NoteVision {
  static Mat rgb(Bitmap b) {
    Mat rgba = new Mat(), rgb = new Mat();
    Utils.bitmapToMat(b, rgba);
    Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB);
    rgba.release();
    return rgb;
  }

  static Bitmap bitmap(Mat rgb) {
    Bitmap b = Bitmap.createBitmap(rgb.cols(), rgb.rows(), Bitmap.Config.ARGB_8888);
    Utils.matToBitmap(rgb, b);
    return b;
  }

  static String quality(Mat rgb, org.json.JSONObject c) {
    Mat small = new Mat(), gray = new Mat(), lap = new Mat(), mask = new Mat();
    MatOfDouble mean = new MatOfDouble(), sd = new MatOfDouble();
    try {
      Imgproc.resize(rgb, small, new Size(384, 384), 0, 0, Imgproc.INTER_AREA);
      Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGB2GRAY);
      Imgproc.Laplacian(gray, lap, CvType.CV_32F);
      Core.meanStdDev(lap, mean, sd);
      double blur = sd.toArray()[0] * sd.toArray()[0];
      Core.compare(gray, new Scalar(250), mask, Core.CMP_GE);
      double over = (double) Core.countNonZero(mask) / gray.total();
      Core.compare(gray, new Scalar(15), mask, Core.CMP_LE);
      double dark = (double) Core.countNonZero(mask) / gray.total();
      if (Math.min(rgb.rows(), rgb.cols()) < (c == null ? 384 : c.optInt("min_side", 384)))
        return "照片尺寸不足，请靠近并使用原图";
      if (blur < (c == null ? 60 : c.optDouble("blur_min", 60))) return "细节模糊，请对焦并保持手机稳定";
      if (over > (c == null ? .15 : c.optDouble("overexposed_max", .15))) return "亮部过多，请避开反光或减弱照明";
      if (dark > (c == null ? .45 : c.optDouble("dark_max", .45))) return "照片偏暗，请补充均匀照明";
      return null;
    } finally {
      small.release();
      gray.release();
      lap.release();
      mask.release();
      mean.release();
      sd.release();
    }
  }

  static Mat rectify(Mat rgb) {
    double scale = Math.min(1, 1200.0 / Math.max(rgb.rows(), rgb.cols()));
    Mat small = new Mat(),
        gray = new Mat(),
        edges = new Mat(),
        hier = new Mat(),
        kernel = Mat.ones(5, 5, CvType.CV_8U);
    List<MatOfPoint> contours = new ArrayList<>();
    MatOfPoint2f quad = null;
    try {
      Imgproc.resize(rgb, small, new Size(), scale, scale);
      Imgproc.cvtColor(small, gray, Imgproc.COLOR_RGB2GRAY);
      Imgproc.GaussianBlur(gray, gray, new Size(5, 5), 0);
      Imgproc.Canny(gray, edges, 40, 120);
      Imgproc.morphologyEx(edges, edges, Imgproc.MORPH_CLOSE, kernel);
      Imgproc.findContours(
          edges, contours, hier, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
      contours.sort((a, b) -> Double.compare(Imgproc.contourArea(b), Imgproc.contourArea(a)));
      for (MatOfPoint contour : contours) {
        if (Imgproc.contourArea(contour) < small.total() * .2) continue;
        MatOfPoint2f curve = new MatOfPoint2f(contour.toArray()), approx = new MatOfPoint2f();
        Imgproc.approxPolyDP(curve, approx, .02 * Imgproc.arcLength(curve, true), true);
        curve.release();
        MatOfPoint polygon = new MatOfPoint(approx.toArray());
        boolean ok = approx.total() == 4 && Imgproc.isContourConvex(polygon);
        polygon.release();
        if (ok) {
          quad = approx;
          break;
        }
        approx.release();
      }
      if (quad == null) throw new IllegalArgumentException("未找到可靠的纸币四边，请将整张正面放入画面");
      Point[] points = quad.toArray();
      for (Point p : points) {
        p.x /= scale;
        p.y /= scale;
      }
      Point[] q = order(points);
      double width = Math.max(dist(q[1], q[0]), dist(q[2], q[3])),
          height = Math.max(dist(q[3], q[0]), dist(q[2], q[1]));
      if (width / Math.max(height, 1) <= 1.4 || width / height >= 2.8)
        throw new IllegalArgumentException("整币形状不符合当前输入条件，请调整角度");
      MatOfPoint2f src = new MatOfPoint2f(q),
          dst =
              new MatOfPoint2f(
                  new Point(0, 0), new Point(999, 0), new Point(999, 499), new Point(0, 499));
      Mat h = Imgproc.getPerspectiveTransform(src, dst), out = new Mat();
      Imgproc.warpPerspective(rgb, out, h, new Size(1000, 500));
      src.release();
      dst.release();
      h.release();
      return out;
    } finally {
      for (Mat m : contours) m.release();
      if (quad != null) quad.release();
      small.release();
      gray.release();
      edges.release();
      hier.release();
      kernel.release();
    }
  }

  private static Point[] order(Point[] p) {
    Point[] q = new Point[4];
    double minS = Double.POSITIVE_INFINITY, maxS = -minS, minD = minS, maxD = maxS;
    for (Point a : p) {
      double s = a.x + a.y, d = a.y - a.x;
      if (s < minS) {
        minS = s;
        q[0] = a;
      }
      if (d < minD) {
        minD = d;
        q[1] = a;
      }
      if (s > maxS) {
        maxS = s;
        q[2] = a;
      }
      if (d > maxD) {
        maxD = d;
        q[3] = a;
      }
    }
    if (new HashSet<>(Arrays.asList(q)).size() != 4) throw new IllegalArgumentException("四角定位失败");
    return q;
  }

  private static double dist(Point a, Point b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  static Mat align(Mat rgb, Mat template, int size) {
    Mat src = new Mat(),
        target = new Mat(),
        ga = new Mat(),
        gb = new Mat(),
        da = new Mat(),
        db = new Mat(),
        empty = new Mat(),
        mask = new Mat();
    MatOfKeyPoint ka = new MatOfKeyPoint(), kb = new MatOfKeyPoint();
    ORB orb = ORB.create(1500);
    DescriptorMatcher matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE_HAMMING);
    List<MatOfDMatch> pairs = new ArrayList<>();
    MatOfPoint2f pa = new MatOfPoint2f(),
        pb = new MatOfPoint2f(),
        corners = new MatOfPoint2f(),
        mapped = new MatOfPoint2f();
    Mat h = null, ones = null, valid = new Mat();
    try {
      Imgproc.resize(rgb, src, new Size(size, size), 0, 0, Imgproc.INTER_AREA);
      Imgproc.resize(template, target, new Size(size, size), 0, 0, Imgproc.INTER_AREA);
      Imgproc.cvtColor(src, ga, Imgproc.COLOR_RGB2GRAY);
      Imgproc.cvtColor(target, gb, Imgproc.COLOR_RGB2GRAY);
      orb.detectAndCompute(ga, empty, ka, da);
      orb.detectAndCompute(gb, empty, kb, db);
      if (da.empty() || db.empty()) throw new IllegalArgumentException("局部细节不足，请重新拍摄指定区域");
      matcher.knnMatch(da, db, pairs, 2);
      List<Point> a = new ArrayList<>(), b = new ArrayList<>();
      KeyPoint[] aks = ka.toArray(), bks = kb.toArray();
      for (MatOfDMatch pair : pairs) {
        DMatch[] m = pair.toArray();
        if (m.length == 2 && m[0].distance < .75 * m[1].distance) {
          a.add(aks[m[0].queryIdx].pt);
          b.add(bks[m[0].trainIdx].pt);
        }
      }
      if (a.size() < 12) throw new IllegalArgumentException("指定区域未能可靠匹配，请重拍");
      pa.fromList(a);
      pb.fromList(b);
      h = Calib3d.findHomography(pa, pb, Calib3d.RANSAC, 3, mask);
      if (h.empty()
          || Core.countNonZero(mask) < 10
          || (double) Core.countNonZero(mask) / mask.total() < .5)
        throw new IllegalArgumentException("区域对齐失败，请减少倾斜");
      Point[] original = {
        new Point(0, 0),
        new Point(size - 1, 0),
        new Point(size - 1, size - 1),
        new Point(0, size - 1)
      };
      corners.fromArray(original);
      Core.perspectiveTransform(corners, mapped, h);
      Point[] mp = mapped.toArray();
      MatOfPoint poly = new MatOfPoint(mp);
      double area = Math.abs(Imgproc.contourArea(poly)) / (size * size);
      boolean convex = Imgproc.isContourConvex(poly);
      poly.release();
      double delta = 0;
      for (int i = 0; i < 4; i++)
        delta =
            Math.max(
                delta,
                Math.max(Math.abs(mp[i].x - original[i].x), Math.abs(mp[i].y - original[i].y)));
      if (!convex || area <= .5 || area >= 2 || delta > size * .35)
        throw new IllegalArgumentException("对齐形变过大，请保持区域完整");
      ones = Mat.ones(size, size, CvType.CV_8U);
      Imgproc.warpPerspective(ones, valid, h, new Size(size, size));
      if (Core.mean(valid).val[0] < .8) throw new IllegalArgumentException("有效区域不足，请重拍");
      Mat out = new Mat();
      Imgproc.warpPerspective(src, out, h, new Size(size, size));
      return out;
    } finally {
      for (Mat m :
          Arrays.asList(
              src, target, ga, gb, da, db, empty, mask, ka, kb, pa, pb, corners, mapped, valid))
        m.release();
      for (Mat m : pairs) m.release();
      if (h != null) h.release();
      if (ones != null) ones.release();
      orb.clear();
      matcher.clear();
    }
  }

  static float[] input(Mat rgb, int size) {
    Mat m = new Mat();
    Imgproc.resize(rgb, m, new Size(size, size), 0, 0, Imgproc.INTER_LINEAR);
    byte[] bytes = new byte[size * size * 3];
    m.get(0, 0, bytes);
    m.release();
    float[] out = new float[bytes.length];
    float[] mean = {.485f, .456f, .406f}, sd = {.229f, .224f, .225f};
    for (int i = 0; i < size * size; i++)
      for (int c = 0; c < 3; c++)
        out[c * size * size + i] = ((bytes[3 * i + c] & 255) / 255f - mean[c]) / sd[c];
    return out;
  }
}
