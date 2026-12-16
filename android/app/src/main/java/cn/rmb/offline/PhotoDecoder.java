package cn.rmb.offline;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import androidx.exifinterface.media.ExifInterface;
import java.io.File;

/** Shared decoding path for previews, front confirmation and model input. */
final class PhotoDecoder {
  private PhotoDecoder() {}
  static int normalize(int turns){return ((turns%4)+4)%4;}

  /** Returns a new bitmap for non-zero rotations; the caller still owns the input. */
  static Bitmap rotate(Bitmap input,int turns){
    int n=normalize(turns);
    if(n==0)return input;
    Matrix m=new Matrix();m.setRotate(n*90);
    return Bitmap.createBitmap(input,0,0,input.getWidth(),input.getHeight(),m,false);
  }

  static Bitmap decode(File file,int max,int turns) throws Exception {
    if(file==null || !file.isFile() || max<=0)throw new IllegalArgumentException("照片无法读取");
    BitmapFactory.Options o=new BitmapFactory.Options();o.inJustDecodeBounds=true;
    BitmapFactory.decodeFile(file.getPath(),o);
    if(o.outWidth<=0 || o.outHeight<=0)throw new IllegalArgumentException("照片无法读取");
    o.inSampleSize=1;while(Math.max(o.outWidth,o.outHeight)/o.inSampleSize>max)o.inSampleSize*=2;
    o.inJustDecodeBounds=false;o.inPreferredConfig=Bitmap.Config.ARGB_8888;
    Bitmap b=BitmapFactory.decodeFile(file.getPath(),o);
    if(b==null)throw new IllegalArgumentException("照片无法读取");
    try{
      int orientation=new ExifInterface(file.getPath()).getAttributeInt(ExifInterface.TAG_ORIENTATION,1);
      Matrix m=new Matrix();
      switch(orientation){
        case 2:m.setScale(-1,1);break;
        case 3:m.setRotate(180);break;
        case 4:m.setScale(1,-1);break;
        case 5:m.setRotate(90);m.postScale(-1,1);break;
        case 6:m.setRotate(90);break;
        case 7:m.setRotate(-90);m.postScale(-1,1);break;
        case 8:m.setRotate(-90);break;
      }
      if(!m.isIdentity()){
        Bitmap normalized=Bitmap.createBitmap(b,0,0,b.getWidth(),b.getHeight(),m,false);
        if(normalized!=b)b.recycle();b=normalized;
      }
      Bitmap rotated=rotate(b,turns);
      if(rotated!=b)b.recycle();return rotated;
    }catch(Exception e){b.recycle();throw e;}
  }
}
