package cn.rmb.offline;

import android.app.Activity;
import android.app.Instrumentation;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.os.Bundle;
import androidx.exifinterface.media.ExifInterface;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;

/** Device-only checks: the preview decoder must rotate the pixels consumed by OpenCV. */
public final class RotationInstrumentation extends Instrumentation {
  private static final int WIDTH = 120, HEIGHT = 80, FULL_SIZE = 2400;
  // Clockwise order: top left, top right, bottom right, bottom left.
  private static final int[] CORNERS = {Color.RED, Color.GREEN, Color.BLUE, Color.YELLOW};
  private final List<File> temporaryFiles = new ArrayList<>();
  private int cases, assertions, jpegFallbacks;

  @Override public void onCreate(Bundle arguments) {
    super.onCreate(arguments);
    start();
  }

  @Override public void onStart() {
    super.onStart();
    Bundle result = new Bundle();
    int resultCode = Activity.RESULT_OK;
    try {
      require(OpenCVLoader.initLocal(), "Native OpenCV did not initialize");
      runChecks();
      result.putString("result", "PASS");
      result.putString("stream", "\nPASS: " + cases + " rotation cases, " + assertions
          + " assertions; JPEG EXIF fallbacks: " + jpegFallbacks + ".\n");
    } catch (Throwable failure) {
      resultCode = Activity.RESULT_CANCELED;
      StringWriter trace = new StringWriter();
      failure.printStackTrace(new PrintWriter(trace));
      result.putString("result", "FAIL");
      result.putString("message", String.valueOf(failure.getMessage()));
      result.putString("stream", "\nFAIL after " + cases + " cases: " + trace + "\n");
    } finally {
      for (File file : temporaryFiles) file.delete();
    }
    result.putInt("rotation_cases", cases);
    result.putInt("rotation_assertions", assertions);
    finish(resultCode, result);
  }

  private void runChecks() throws Exception {
    Fixture plain = createPlainPng();
    for (int turns = 0; turns < 4; turns++) {
      assertDecoded("PNG clockwise " + turns, plain, FULL_SIZE, turns,
          (turns & 1) == 0 ? WIDTH : HEIGHT,
          (turns & 1) == 0 ? HEIGHT : WIDTH, rotateCorners(CORNERS, turns));
    }
    assertDecoded("four right turns are identity", plain, FULL_SIZE, 4,
        WIDTH, HEIGHT, CORNERS);
    assertDecoded("left turn uses clockwise modulo", plain, FULL_SIZE, -1,
        HEIGHT, WIDTH, rotateCorners(CORNERS, 3));
    // UI rotation accumulates normalized quarter turns: left = 3, then right = 1.
    assertDecoded("left then right are identity", plain, FULL_SIZE, 3 + 1,
        WIDTH, HEIGHT, CORNERS);
    assertDecoded("four left turns are identity", plain, FULL_SIZE, -4,
        WIDTH, HEIGHT, CORNERS);

    // A non-square fixture detects width/height swaps as well as mirrored corner order.
    assertDecoded("sampled PNG", plain, 39, 0, 30, 20, CORNERS);
    assertDecoded("sampled PNG clockwise", plain, 39, 1, 20, 30,
        rotateCorners(CORNERS, 1));

    // These arrays describe standard EXIF normalization before any manual rotation.
    int[] orientations = {
      ExifInterface.ORIENTATION_FLIP_HORIZONTAL,
      ExifInterface.ORIENTATION_TRANSPOSE,
      ExifInterface.ORIENTATION_TRANSVERSE,
      ExifInterface.ORIENTATION_ROTATE_90
    };
    int[][] cornerOrders = {
      {1, 0, 3, 2}, // EXIF 2: horizontal reflection.
      {0, 3, 2, 1}, // EXIF 5: reflection across the top-left / bottom-right diagonal.
      {2, 1, 0, 3}, // EXIF 7: reflection across the other diagonal.
      {3, 0, 1, 2}  // EXIF 6: clockwise 90 degrees.
    };
    for (int index = 0; index < orientations.length; index++) {
      Fixture tagged = createExifFixture(orientations[index]);
      int[] normalizedCorners = reorder(tagged.decodedCorners, cornerOrders[index]);
      boolean exifSwapsAxes = orientations[index] != ExifInterface.ORIENTATION_FLIP_HORIZONTAL;
      int exifWidth = exifSwapsAxes ? HEIGHT : WIDTH;
      int exifHeight = exifSwapsAxes ? WIDTH : HEIGHT;
      for (int turns = 0; turns < 4; turns++) {
        assertDecoded("EXIF " + orientations[index] + " then clockwise " + turns,
            tagged, FULL_SIZE, turns,
            (turns & 1) == 0 ? exifWidth : exifHeight,
            (turns & 1) == 0 ? exifHeight : exifWidth,
            rotateCorners(normalizedCorners, turns));
      }
    }
  }

  private Fixture createPlainPng() throws Exception {
    File file = writeFixture(Bitmap.CompressFormat.PNG, ".png");
    Bitmap source = readRaw(file);
    try {
      require(source.getWidth() == WIDTH && source.getHeight() == HEIGHT,
          "PNG fixture dimensions changed");
      int[] decoded = bitmapCorners(source);
      for (int i = 0; i < 4; i++) assertColor("lossless PNG corner " + i, decoded[i], CORNERS[i], 0);
      return new Fixture(file, decoded, 0, hash(file));
    } finally {
      source.recycle();
    }
  }

  private Fixture createExifFixture(int orientation) throws Exception {
    File file = writeFixture(Bitmap.CompressFormat.PNG, ".png");
    int tolerance = 0;
    try {
      tagAndReadBack(file, orientation);
    } catch (IOException | UnsupportedOperationException unsupportedPng) {
      // Some ExifInterface/platform combinations cannot write PNG EXIF. Keep the
      // same test against a JPEG, comparing its decoded baseline rather than
      // assuming that lossy encoding preserves the generated RGB values.
      file.delete();
      file = writeFixture(Bitmap.CompressFormat.JPEG, ".jpg");
      tagAndReadBack(file, orientation);
      tolerance = 3;
      jpegFallbacks++;
    }
    Bitmap raw = readRaw(file);
    try {
      require(raw.getWidth() == WIDTH && raw.getHeight() == HEIGHT,
          "EXIF fixture raw dimensions changed");
      int[] decoded = bitmapCorners(raw);
      for (int i = 0; i < 4; i++) {
        assertColor("EXIF fixture source corner " + i, decoded[i], CORNERS[i], tolerance == 0 ? 0 : 16);
      }
      return new Fixture(file, decoded, tolerance, hash(file));
    } finally {
      raw.recycle();
    }
  }

  private void tagAndReadBack(File file, int orientation) throws IOException {
    ExifInterface writer = new ExifInterface(file.getPath());
    writer.setAttribute(ExifInterface.TAG_ORIENTATION, Integer.toString(orientation));
    writer.saveAttributes();
    int actual = new ExifInterface(file.getPath()).getAttributeInt(
        ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_UNDEFINED);
    require(actual == orientation, "Fixture EXIF readback was " + actual + ", expected " + orientation);
  }

  private File writeFixture(Bitmap.CompressFormat format, String suffix) throws Exception {
    File file = File.createTempFile("rotation-fixture-", suffix, getTargetContext().getCacheDir());
    temporaryFiles.add(file);
    Bitmap bitmap = Bitmap.createBitmap(WIDTH, HEIGHT, Bitmap.Config.ARGB_8888);
    try {
      int[] pixels = new int[WIDTH * HEIGHT];
      for (int y = 0; y < HEIGHT; y++) {
        for (int x = 0; x < WIDTH; x++) {
          int corner = y < HEIGHT / 2 ? (x < WIDTH / 2 ? 0 : 1) : (x < WIDTH / 2 ? 3 : 2);
          pixels[y * WIDTH + x] = CORNERS[corner];
        }
      }
      bitmap.setPixels(pixels, 0, WIDTH, 0, 0, WIDTH, HEIGHT);
      try (FileOutputStream output = new FileOutputStream(file)) {
        require(bitmap.compress(format, 100, output), "Fixture encoding failed");
      }
    } finally {
      bitmap.recycle();
    }
    return file;
  }

  private Bitmap readRaw(File file) {
    BitmapFactory.Options options = new BitmapFactory.Options();
    options.inPreferredConfig = Bitmap.Config.ARGB_8888;
    Bitmap bitmap = BitmapFactory.decodeFile(file.getPath(), options);
    require(bitmap != null, "Fixture cannot be decoded");
    return bitmap;
  }

  private void assertDecoded(String label, Fixture fixture, int max, int turns,
      int expectedWidth, int expectedHeight, int[] expectedCorners) throws Exception {
    Bitmap bitmap = null;
    Mat rgb = null;
    try {
      bitmap = PhotoDecoder.decode(fixture.file, max, turns);
      require(bitmap != null, label + ": decoder returned null");
      require(bitmap.getWidth() == expectedWidth && bitmap.getHeight() == expectedHeight,
          label + ": bitmap is " + bitmap.getWidth() + "x" + bitmap.getHeight()
              + ", expected " + expectedWidth + "x" + expectedHeight);
      require(Math.max(bitmap.getWidth(), bitmap.getHeight()) <= max,
          label + ": decoder exceeded its sample bound");
      int[] actualCorners = bitmapCorners(bitmap);
      for (int i = 0; i < 4; i++) {
        assertColor(label + ": bitmap corner " + i, actualCorners[i], expectedCorners[i], fixture.tolerance);
      }

      // This is the exact native conversion used before quality checks and model
      // analysis. ImageView rotation alone cannot satisfy these assertions.
      rgb = NoteVision.rgb(bitmap);
      require(rgb.cols() == expectedWidth && rgb.rows() == expectedHeight && rgb.channels() == 3,
          label + ": native RGB dimensions/channels do not match rotated bitmap");
      int[][] locations = cornerLocations(expectedWidth, expectedHeight);
      for (int i = 0; i < 4; i++) {
        double[] pixel = rgb.get(locations[i][1], locations[i][0]);
        require(pixel != null && pixel.length == 3, label + ": native corner pixel missing");
        int nativeColor = Color.rgb((int) pixel[0], (int) pixel[1], (int) pixel[2]);
        assertColor(label + ": native RGB corner " + i, nativeColor, expectedCorners[i], fixture.tolerance);
      }
      require(Arrays.equals(fixture.originalHash, hash(fixture.file)),
          label + ": decoding changed source file bytes or EXIF metadata");
      cases++;
    } finally {
      if (rgb != null) rgb.release();
      if (bitmap != null) bitmap.recycle();
    }
  }

  private static int[] rotateCorners(int[] input, int turns) {
    int[] output = new int[4];
    int clockwise = Math.floorMod(turns, 4);
    for (int i = 0; i < 4; i++) output[i] = input[Math.floorMod(i - clockwise, 4)];
    return output;
  }

  private static int[] reorder(int[] input, int[] order) {
    int[] output = new int[4];
    for (int i = 0; i < 4; i++) output[i] = input[order[i]];
    return output;
  }

  private static int[][] cornerLocations(int width, int height) {
    return new int[][] {{2, 2}, {width - 3, 2}, {width - 3, height - 3}, {2, height - 3}};
  }

  private static int[] bitmapCorners(Bitmap bitmap) {
    int[][] locations = cornerLocations(bitmap.getWidth(), bitmap.getHeight());
    int[] colors = new int[4];
    for (int i = 0; i < 4; i++) colors[i] = bitmap.getPixel(locations[i][0], locations[i][1]);
    return colors;
  }

  private void assertColor(String label, int actual, int expected, int tolerance) {
    require(Math.abs(Color.red(actual) - Color.red(expected)) <= tolerance
            && Math.abs(Color.green(actual) - Color.green(expected)) <= tolerance
            && Math.abs(Color.blue(actual) - Color.blue(expected)) <= tolerance,
        label + ": got RGB " + Color.red(actual) + "," + Color.green(actual) + "," + Color.blue(actual)
            + "; expected " + Color.red(expected) + "," + Color.green(expected) + "," + Color.blue(expected));
  }

  private static byte[] hash(File file) throws Exception {
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    try (FileInputStream input = new FileInputStream(file)) {
      byte[] buffer = new byte[8192];
      int count;
      while ((count = input.read(buffer)) != -1) digest.update(buffer, 0, count);
    }
    return digest.digest();
  }

  private void require(boolean condition, String message) {
    assertions++;
    if (!condition) throw new AssertionError(message);
  }

  private static final class Fixture {
    final File file;
    final int[] decodedCorners;
    final int tolerance;
    final byte[] originalHash;

    Fixture(File file, int[] decodedCorners, int tolerance, byte[] originalHash) {
      this.file = file;
      this.decodedCorners = decodedCorners;
      this.tolerance = tolerance;
      this.originalHash = originalHash;
    }
  }
}
