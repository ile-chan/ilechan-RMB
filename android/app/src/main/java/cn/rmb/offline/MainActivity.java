package cn.rmb.offline;

import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import androidx.activity.ComponentActivity;
import androidx.activity.OnBackPressedCallback;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.core.content.FileProvider;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import com.google.android.material.appbar.MaterialToolbar;
import com.google.android.material.button.MaterialButton;
import com.google.android.material.card.MaterialCardView;
import com.google.android.material.checkbox.MaterialCheckBox;
import com.google.android.material.progressindicator.LinearProgressIndicator;
import com.google.android.material.snackbar.Snackbar;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;

/** Native offline workflow. The two photographs must show the same physical note. */
public class MainActivity extends ComponentActivity {
  private static final int HOME=0, METHOD=1, ACQUIRE=2, CONFIRM=3, ANALYZING=4, RESULT=5, REVIEW=6, COMPLETE=7, PHOTO_REVIEW=8, PHOTO_LOADING=9;
  private final ExecutorService worker=Executors.newSingleThreadExecutor();
  private LinearLayout root,content,footer;
  private MaterialButton primary;
  private ActivityResultLauncher<Uri> camera;
  private ActivityResultLauncher<String> picker;
  private ModelEngine engine;
  private volatile boolean closed;
  private boolean initialized,modelReady,external,busy,frontComplete,scopeConfirmed;
  private int screen=HOME,stage=0,method=0,generation=0,externalStage=0,reviewReturn=HOME;
  private File frontFile,detailFile,heatFile,pendingFile,draftFile;
  private int draftTurns=0,frontTurns=0;
  private Bitmap draftPreview;
  private ImageView draftImage;
  private ModelEngine.Analysis.Kind resultKind=ModelEngine.Analysis.Kind.UNAVAILABLE;
  private String resultDetail="",notice="",geometry="";
  private final boolean[] reviewed=new boolean[3];

  @Override public void onCreate(Bundle state){
    super.onCreate(state);restore(state);
    camera=registerForActivityResult(new ActivityResultContracts.TakePicture(){
      @Override public Intent createIntent(Context c,Uri output){
        Intent i=super.createIntent(c,output);
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
        i.setClipData(ClipData.newRawUri("camera-output",output));return i;
      }
    },saved->{
      File f=pendingFile;pendingFile=null;external=false;
      if(!saved || f==null || !f.isFile() || f.length()==0){
        deleteOwned(f);notice=saved?"相机未保存照片，请重拍或从相册选择。":"已取消拍摄，可以重拍或从相册选择。";render();
      }else beginPhotoReview(f,externalStage);
    });
    picker=registerForActivityResult(new ActivityResultContracts.GetContent(),uri->{
      external=false;
      if(uri==null){notice="已取消选择，原有步骤已保留。";render();return;}
      startImport(uri,externalStage);
    });
    WindowCompat.setDecorFitsSystemWindows(getWindow(),false);
    boolean dark=(getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK)==Configuration.UI_MODE_NIGHT_YES;
    WindowCompat.getInsetsController(getWindow(),getWindow().getDecorView()).setAppearanceLightStatusBars(!dark);
    WindowCompat.getInsetsController(getWindow(),getWindow().getDecorView()).setAppearanceLightNavigationBars(!dark);
    getOnBackPressedDispatcher().addCallback(this,new OnBackPressedCallback(true){@Override public void handleOnBackPressed(){back();}});
    render();
    worker.execute(()->{
      if(OpenCVLoader.initLocal())engine=new ModelEngine(this);
      runOnUiThread(()->{if(closed)return;initialized=true;modelReady=engine!=null && engine.ready();if(!busy && !external)render();});
    });
  }
  private int dp(float n){return Math.round(n*getResources().getDisplayMetrics().density);}
  private int color(int id){return getColor(id);}
  private LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
  private LinearLayout.LayoutParams lp(int w,int h){return new LinearLayout.LayoutParams(w,h);}
  private void gap(LinearLayout p,int n){View v=new View(this);p.addView(v,lp(1,dp(n)));}
  private TextView text(String s,int size,int ink,boolean bold){
    TextView t=new TextView(this);t.setText(s);t.setTextSize(size);t.setTextColor(color(ink));t.setLineSpacing(dp(3),1f);
    if(bold)t.setTypeface(Typeface.create("sans-serif",Typeface.BOLD));return t;
  }
  private void heading(String s,String sub){content.addView(text(s,28,R.color.on_surface,true));gap(content,8);content.addView(text(sub,16,R.color.on_surface_variant,false));gap(content,24);}
  private void body(String s){content.addView(text(s,16,R.color.on_surface_variant,false));}
  private void section(String title,String description){gap(content,24);content.addView(text(title,18,R.color.on_surface,true));gap(content,8);body(description);}
  private GradientDrawable background(int tone,int radius){GradientDrawable d=new GradientDrawable();d.setColor(color(tone));d.setCornerRadius(dp(radius));return d;}
  private MaterialCardView card(LinearLayout child,int tone,int stroke){
    MaterialCardView v=new MaterialCardView(this);v.setRadius(dp(16));v.setCardElevation(0);v.setCardBackgroundColor(color(tone));v.setStrokeWidth(stroke==0?0:dp(1));
    if(stroke!=0)v.setStrokeColor(color(stroke));v.addView(child);return v;
  }
  private void panel(String title,String detail,int tone,int ink){
    LinearLayout c=column();c.setPadding(dp(16),dp(16),dp(16),dp(16));c.addView(text(title,16,ink,true));gap(c,6);c.addView(text(detail,15,ink,false));
    content.addView(card(c,tone,0),lp(-1,-2));
  }
  private MaterialButton button(String label,int style,Runnable action){
    int attr=style==0?com.google.android.material.R.attr.materialButtonStyle:style==1?com.google.android.material.R.attr.materialButtonOutlinedStyle:com.google.android.material.R.attr.borderlessButtonStyle;
    MaterialButton b=new MaterialButton(this,null,attr);b.setText(label);b.setAllCaps(false);b.setTextSize(16);b.setCornerRadius(dp(14));b.setMinHeight(dp(56));
    b.setInsetTop(0);b.setInsetBottom(0);b.setPadding(dp(16),dp(12),dp(16),dp(12));b.setMaxLines(3);b.setOnClickListener(v->action.run());return b;
  }
  private void actions(String label,Runnable action,String secondary,Runnable secondaryAction){
    primary=button(label,0,action);footer.addView(primary,lp(-1,-2));
    if(secondary!=null){gap(footer,8);footer.addView(button(secondary,2,secondaryAction),lp(-1,-2));}
  }
  private void inlineButton(String label,Runnable r){content.addView(button(label,1,r),lp(-1,-2));}
  private void progress(int active){
    LinearLayout row=new LinearLayout(this);row.setGravity(Gravity.CENTER_VERTICAL);
    for(int i=0;i<2;i++){
      TextView t=text(i==0?"1  完整正面":"2  衣领特写",14,i==active?R.color.on_primary_container:R.color.on_surface_variant,i==active);
      t.setGravity(Gravity.CENTER);t.setPadding(dp(8),dp(12),dp(8),dp(12));t.setBackground(background(i==active?R.color.primary_container:R.color.surface_subtle,12));
      row.addView(t,new LinearLayout.LayoutParams(0,-2,1));if(i==0){View v=new View(this);row.addView(v,lp(dp(8),1));}
    }
    content.addView(row,lp(-1,-2));gap(content,24);
  }
  private void render(){
    if(closed)return;
    if(draftImage!=null){draftImage.setImageDrawable(null);draftImage=null;}
    root=column();root.setBackgroundColor(color(R.color.surface));
    ViewCompat.setOnApplyWindowInsetsListener(root,(v,i)->{
      androidx.core.graphics.Insets bars=i.getInsets(WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.displayCutout());v.setPadding(bars.left,bars.top,bars.right,bars.bottom);return i;
    });
    MaterialToolbar bar=new MaterialToolbar(this);bar.setTitle(screen==HOME?"人民币辅助检查":screen==REVIEW || screen==COMPLETE?"人工复核":"100元 · 2015版");
    bar.setTitleTextColor(color(R.color.on_surface));bar.setBackgroundColor(color(R.color.surface));
    if(screen!=HOME){bar.setNavigationIcon(R.drawable.ic_back);bar.setNavigationContentDescription("返回上一步");bar.setNavigationOnClickListener(v->back());}
    root.addView(bar,lp(-1,dp(64)));
    ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);content=column();content.setPadding(dp(24),dp(8),dp(24),dp(24));scroll.addView(content);
    root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));footer=column();footer.setPadding(dp(24),dp(12),dp(24),dp(12));root.addView(footer,lp(-1,-2));primary=null;
    switch(screen){case HOME:home();break;case METHOD:methodPage();break;case ACQUIRE:acquire();break;case CONFIRM:confirm();break;case ANALYZING:analyzing();break;case RESULT:result();break;case REVIEW:review();break;case COMPLETE:complete();break;case PHOTO_REVIEW:photoReview();break;case PHOTO_LOADING:loadingPhoto();break;}
    if(footer.getChildCount()==0)footer.setVisibility(View.GONE);setContentView(root);ViewCompat.requestApplyInsets(root);
  }
  private void home(){
    heading("选择纸币面额","从一张纸币开始，了解它的防伪细节。");
    int[] values={100,50,20,10,5,1};
    for(int row=0;row<3;row++){
      LinearLayout r=new LinearLayout(this);
      for(int col=0;col<2;col++){
        int value=values[row*2+col];boolean enabled=value==100;
        LinearLayout c=column();c.setPadding(dp(18),dp(18),dp(18),dp(16));c.setMinimumHeight(dp(128));
        c.addView(text(value+" 元",34,enabled?R.color.on_primary_container:R.color.disabled_text,true));gap(c,8);c.addView(text(enabled?"开始检查":"未开放",14,enabled?R.color.on_primary_container:R.color.disabled_text,false));
        MaterialCardView v=card(c,enabled?R.color.primary_container:R.color.surface_subtle,enabled?R.color.primary:0);v.setEnabled(enabled);v.setClickable(enabled);v.setFocusable(enabled);
        v.setContentDescription(value+"元，"+(enabled?"2015版，开始检查":"未开放"));if(enabled)v.setOnClickListener(view->{screen=METHOD;notice="";render();});
        r.addView(v,new LinearLayout.LayoutParams(0,-2,1));if(col==0){View spacer=new View(this);r.addView(spacer,lp(dp(12),1));}
      }
      content.addView(r,lp(-1,-2));gap(content,12);
    }
    gap(content,8);body("当前仅支持2015版100元。图像分析提供局部差异线索，需结合人工复核。");gap(content,16);inlineButton("查看人工复核指南",()->openReview(HOME));
  }
  private void methodPage(){
    heading("如何提供照片？","需要同一张纸币的完整正面和衣领特写，共两张照片。");
    option("拍摄纸币","使用手机自带相机，支持点击对焦。",R.drawable.ic_camera,0);gap(content,16);option("上传已有图片","从相册依次选择两张原图。",R.drawable.ic_photo,1);
    section("开始前确认","仅检查2015版100元。保持均匀光照、平整摆放；衣领特写要清楚显示领口和相邻衣服边界。");gap(content,20);resourceState();gap(content,20);body("照片在手机本地处理，不会上传。检查结果不确认纸币真伪。");
  }
  private void option(String title,String sub,int icon,int choice){
    LinearLayout c=column();c.setPadding(dp(20),dp(20),dp(20),dp(20));ImageView image=new ImageView(this);image.setImageResource(icon);image.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
    c.addView(image,lp(dp(32),dp(32)));gap(c,16);c.addView(text(title,21,R.color.on_surface,true));gap(c,8);c.addView(text(sub,15,R.color.on_surface_variant,false));
    MaterialCardView v=card(c,R.color.surface_card,R.color.outline);v.setClickable(true);v.setFocusable(true);v.setOnClickListener(view->{method=choice;stage=0;notice="";screen=ACQUIRE;render();});content.addView(v,lp(-1,-2));
  }
  private void resourceState(){
    if(!initialized){LinearProgressIndicator p=new LinearProgressIndicator(this);p.setIndeterminate(true);content.addView(p,lp(-1,dp(4)));gap(content,8);body("正在准备离线检查…");}
    else if(!modelReady)panel("离线检查暂不可用","本地资源未能加载。请重新打开应用，也可以先查看人工复核指南。",R.color.warning_container,R.color.warning);
    else body("离线检查已就绪");
  }
  private void acquire(){
    progress(stage);heading(stage==0?"先提供完整正面":"再提供衣领特写",stage==0?"将纸币正面完整放入画面，四个边角都要看得见。":"使用同一张纸币，清楚拍到领口和相邻衣服边界。");
    if(stage==0){
      ImageView guide=new ImageView(this);guide.setImageResource(R.drawable.ic_note_frame);guide.setContentDescription("整张纸币取景示意，四角完整入镜");guide.setBackground(background(R.color.surface_subtle,16));guide.setPadding(dp(20),dp(20),dp(20),dp(20));content.addView(guide,lp(-1,dp(196)));gap(content,12);body("取景示意 · 正面四角完整入镜");
    }else{
      assetImage("models/2015_collar.png","衣领取景参考，包含领口和相邻衣服边界",228);gap(content,12);body("衣领取景参考 · 图像示例");gap(content,20);panel("同一张纸币","完整正面已确认，请继续提供它的衣领特写。",R.color.primary_container,R.color.on_primary_container);
    }
    section(stage==0?"拍摄提示":"让细节清晰",stage==0?"放在平整、无反光的背景上，手机正对纸币。使用原图，避免滤镜和美化。":"近距离无法对焦时，稍微拉远手机；可在系统相机中切换适合近摄的镜头。拍清楚后再确认，不必让手机贴住纸币。");
    if(!notice.isEmpty()){gap(content,20);panel("请检查照片",notice,R.color.warning_container,R.color.warning);}
    if(!modelReady){gap(content,16);resourceState();}
    actions(external?"等待照片返回…":method==0?"打开相机拍摄":"从相册选择图片",()->launchPhoto(method),method==0?"改为上传已有图片":"改为拍照",()->{method=1-method;notice="";render();});primary.setEnabled(initialized && modelReady && !external);
    if(external)for(int i=0;i<footer.getChildCount();i++)footer.getChildAt(i).setEnabled(false);
  }
  private void confirm(){
    progress(0);heading("确认这张纸币","请根据实体纸币核对，下列信息由你确认。");photo(frontFile,"所选纸币完整正面",210,frontTurns);gap(content,16);if(!geometry.isEmpty()){body(geometry);gap(content,12);}
    MaterialCheckBox complete=check("正面四个边角完整入镜",frontComplete),scope=check("确认是2015版100元（可查看背面年号）",scopeConfirmed);
    content.addView(complete,lp(-1,-2));gap(content,8);content.addView(scope,lp(-1,-2));section("下一张：衣领特写","这两张照片必须来自同一张实体纸币。应用当前没有自动识别面额和版本。");
    actions("继续提供衣领特写",()->{stage=1;screen=ACQUIRE;notice="";render();},"重新选择完整正面",()->{stage=0;screen=ACQUIRE;frontComplete=false;scopeConfirmed=false;render();});primary.setEnabled(frontComplete && scopeConfirmed);
    complete.setOnCheckedChangeListener((b,on)->{frontComplete=on;primary.setEnabled(frontComplete && scopeConfirmed);});scope.setOnCheckedChangeListener((b,on)->{scopeConfirmed=on;primary.setEnabled(frontComplete && scopeConfirmed);});
  }
  private void photoReview(){
    progress(stage);
    heading("确认照片方向",stage==0?"将纸币正面转到文字可正常阅读的方向。":"将衣领转到头像在上、衣服在下的方向。");
    try{
      if(draftPreview==null)draftPreview=PhotoDecoder.decode(draftFile,960,0);
      draftImage=new ImageView(this);draftImage.setScaleType(ImageView.ScaleType.FIT_CENTER);
      draftImage.setContentDescription(stage==0?"待检查的完整正面照片":"待检查的衣领特写照片");
      draftImage.setBackground(background(R.color.surface_subtle,16));draftImage.setPadding(dp(8),dp(8),dp(8),dp(8));
      draftImage.setImageBitmap(PhotoDecoder.rotate(draftPreview,draftTurns));content.addView(draftImage,lp(-1,dp(256)));
      gap(content,16);
      LinearLayout row=new LinearLayout(this);
      row.addView(button("左转90°",1,()->rotateDraft(-1)),new LinearLayout.LayoutParams(0,-2,1));
      View spacer=new View(this);row.addView(spacer,lp(dp(12),1));
      row.addView(button("右转90°",1,()->rotateDraft(1)),new LinearLayout.LayoutParams(0,-2,1));
      content.addView(row,lp(-1,-2));gap(content,16);
      body("已手动旋转"+(draftTurns*90)+"°。确认后按当前方向检查，原始照片文件保持不变。");
      actions("使用这张照片，开始检查",this::confirmDraft,method==0?"重新拍摄":"重新选择图片",()->{discardDraft();screen=ACQUIRE;notice="";render();launchPhoto(method);});
      primary.setEnabled(initialized && modelReady && !busy);
    }catch(Exception e){
      panel("照片无法读取","请重新拍摄或选择可正常打开的原图。",R.color.warning_container,R.color.warning);
      actions(method==0?"重新拍摄":"重新选择图片",()->{discardDraft();screen=ACQUIRE;render();launchPhoto(method);},null,null);
    }
  }
  private void rotateDraft(int change){if(screen!=PHOTO_REVIEW || busy || draftFile==null)return;draftTurns=PhotoDecoder.normalize(draftTurns+change);render();}
  private void discardDraft(){
    if(draftImage!=null){draftImage.setImageDrawable(null);draftImage=null;}
    deleteOwned(draftFile);draftFile=null;draftPreview=null;draftTurns=0;
  }
  private void confirmDraft(){
    if(screen!=PHOTO_REVIEW || busy || !modelReady || draftFile==null)return;
    final File selected=draftFile;final int turns=draftTurns,which=stage;
    // The worker owns the file from this point; reset/back must not delete it.
    draftFile=null;draftPreview=null;draftTurns=0;
    processPhoto(selected,which,turns);
  }
  private void loadingPhoto(){
    progress(stage);heading("正在读取照片","读取完成后，可以先调整方向，再开始检查。");
    LinearProgressIndicator p=new LinearProgressIndicator(this);p.setIndeterminate(true);content.addView(p,lp(-1,dp(4)));
    actions("取消并返回",this::cancelAnalysis,null,null);
  }
  private MaterialCheckBox check(String s,boolean selected){MaterialCheckBox c=new MaterialCheckBox(this);c.setText(s);c.setTextSize(16);c.setTextColor(color(R.color.on_surface));c.setMinHeight(dp(56));c.setPadding(0,dp(8),0,dp(8));c.setChecked(selected);return c;}
  private void analyzing(){
    progress(stage);heading(stage==0?"正在检查照片":"正在分析衣领",stage==0?"读取完整正面，检查清晰度和取景。":"对齐衣领细节，与本地参考图像比较。");LinearProgressIndicator p=new LinearProgressIndicator(this);p.setIndeterminate(true);content.addView(p,lp(-1,dp(4)));gap(content,24);body("照片仅在这台手机上处理。完成后会引导你进行人工复核。");actions("取消并返回",this::cancelAnalysis,null,null);
  }
  private void result(){
    boolean valid=resultKind==ModelEngine.Analysis.Kind.CLEAR || resultKind==ModelEngine.Analysis.Kind.DIFFERENCE,difference=resultKind==ModelEngine.Analysis.Kind.DIFFERENCE;
    String title=resultKind==ModelEngine.Analysis.Kind.CLEAR?"未发现明显异常":difference?"发现可疑差异":resultKind==ModelEngine.Analysis.Kind.QUALITY?"照片需要重拍":"本次暂无法分析";
    heading(title,"本次范围：2015版100元 · 正面衣领");
    if(valid){
      panel(difference?"请结合实体纸币复核":"图像分析已完成",difference?"局部差异也可能由折痕、污损或光照造成，请继续人工检查。":"当前照片中的衣领细节未出现明显差异，请继续完成人工检查。",difference?R.color.warning_container:R.color.success_container,difference?R.color.warning:R.color.success);
      gap(content,24);photo(heatFile,"本次衣领差异热图，彩色区域表示与参考图像的差异",224);gap(content,10);body("衣领差异热图 · 暖色代表差异较大，不等同于假币位置。");section("接下来，检查实体纸币","照片无法替代透光、转动和触摸。当前模型没有假币验证，结果不确认纸币真伪。");actions("继续人工复核",()->openReview(RESULT),"重新提供衣领特写",this::retakeDetail);
    }else{
      panel("可以这样处理",resultDetail.isEmpty()?"请参照取景示例重新拍摄，或选择清晰的原图。":resultDetail,R.color.warning_container,R.color.warning);section("也可以先人工检查","透光看水印，改变角度看光变数字，触摸凹印区域。对纸币仍有疑问时，可进一步通过银行核验。");actions("重新提供衣领特写",this::retakeDetail,"查看人工复核指南",()->openReview(RESULT));
    }
  }
  private void retakeDetail(){generation++;stage=1;screen=ACQUIRE;notice="";Arrays.fill(reviewed,false);render();}
  private void openReview(int from){reviewReturn=from;Arrays.fill(reviewed,false);screen=REVIEW;render();}
  private void review(){
    heading("再检查一下实体纸币","以下方法适用于2015版100元。请拿起纸币，按步骤实际观察。");TextView count=text(reviewCount()+" / 3 项已观察",15,R.color.primary,true);content.addView(count);gap(content,8);LinearProgressIndicator p=new LinearProgressIndicator(this);p.setMax(3);p.setProgress(reviewCount());content.addView(p,lp(-1,dp(4)));gap(content,24);
    String[] titles={"透光看水印","转动看光变数字","触摸凹印区域"},descriptions={"将纸币对着光，查看左侧空白处的人像水印，以及横号码下方的“100”白水印。","改变观察角度，留意票面中部“100”的金色与绿色变化，以及亮光带的移动。","用指腹轻触正面的人像和“中国人民银行”行名，感受凹凸的印刷纹理。"};
    for(int i=0;i<3;i++){
      int index=i;LinearLayout c=column();c.setPadding(dp(18),dp(18),dp(18),dp(8));c.addView(text((i+1)+"  "+titles[i],20,R.color.on_surface,true));gap(c,8);c.addView(text(descriptions[i],16,R.color.on_surface_variant,false));gap(c,12);MaterialCheckBox checkbox=check("我已完成这项观察",reviewed[i]);c.addView(checkbox,lp(-1,-2));
      checkbox.setOnCheckedChangeListener((b,on)->{reviewed[index]=on;count.setText(reviewCount()+" / 3 项已观察");p.setProgress(reviewCount(),true);primary.setEnabled(reviewCount()==3);});content.addView(card(c,R.color.surface_card,R.color.outline),lp(-1,-2));gap(content,16);
    }
    body("勾选仅记录你做完了观察，不代表软件确认这些特征合格。仍有疑问的纸币，请通过银行进一步核验。");gap(content,16);inlineButton("查看防伪知识来源",this::source);actions("完成人工复核",()->{screen=COMPLETE;render();},null,null);primary.setEnabled(reviewCount()==3);
  }
  private int reviewCount(){int n=0;for(boolean b:reviewed)if(b)n++;return n;}
  private void complete(){
    heading("已完成复核流程",reviewReturn==HOME?"三项人工观察已结束。":"图像分析和三项人工观察已结束。");panel("请综合判断","如果观察到的特征不清楚或仍有疑问，可携带纸币通过银行进一步核验。应用不会出具真伪鉴定结论。",R.color.primary_container,R.color.on_primary_container);section("再检查一张？","返回首页，选择100元并提供新纸币的两张照片。");actions("返回首页",this::resetFlow,"返回复核步骤",()->{screen=REVIEW;render();});
  }
  private void source(){try{startActivity(new Intent(Intent.ACTION_VIEW,Uri.parse("https://www.cib.com.cn/cn/minipage/edu/10_2.html")));}catch(Exception e){Snackbar.make(root,"无法打开浏览器。资料：2015版100元纸币防伪特征公众介绍。",Snackbar.LENGTH_LONG).show();}}
  private void photo(File f,String description,int height){photo(f,description,height,0);}
  private void photo(File f,String description,int height,int turns){
    ImageView image=new ImageView(this);image.setContentDescription(description);image.setScaleType(ImageView.ScaleType.FIT_CENTER);image.setBackground(background(R.color.surface_subtle,16));image.setPadding(dp(8),dp(8),dp(8),dp(8));try{if(f!=null && f.isFile())image.setImageBitmap(PhotoDecoder.decode(f,960,turns));}catch(Exception ignored){}content.addView(image,lp(-1,dp(height)));
  }
  private void assetImage(String name,String description,int height){
    ImageView image=new ImageView(this);image.setContentDescription(description);image.setScaleType(ImageView.ScaleType.FIT_CENTER);image.setBackground(background(R.color.surface_subtle,16));image.setPadding(dp(12),dp(12),dp(12),dp(12));try(InputStream in=getAssets().open(name)){image.setImageBitmap(BitmapFactory.decodeStream(in));}catch(Exception ignored){}content.addView(image,lp(-1,dp(height)));
  }
  private File newPhoto() throws Exception{File folder=new File(getCacheDir(),"system-capture");if(!folder.isDirectory() && !folder.mkdirs())throw new Exception("拍摄目录无法创建");return File.createTempFile("shot-",".jpg",folder);}
  private void launchPhoto(int choice){
    if(busy || external || !modelReady)return;externalStage=stage;external=true;notice="";render();
    try{if(choice==0){pendingFile=newPhoto();camera.launch(FileProvider.getUriForFile(this,getPackageName()+".capture",pendingFile));}else picker.launch("image/*");}
    catch(Exception e){deleteOwned(pendingFile);pendingFile=null;external=false;notice=choice==0?"无法打开系统相机，请用手机相机拍好后上传已有图片。":"无法打开相册，请稍后重试或改为拍照。";render();}
  }
  private void startImport(Uri uri,int which){
    int request=++generation;busy=true;stage=which;screen=PHOTO_LOADING;render();
    worker.execute(()->{
      File f=null;
      try{f=newPhoto();try(InputStream in=getContentResolver().openInputStream(uri);OutputStream out=new FileOutputStream(f)){
        if(in==null)throw new Exception("照片无法读取");byte[] buffer=new byte[65536];int n;long bytes=0;
        while((n=in.read(buffer))!=-1){bytes+=n;if(bytes>100*1024*1024)throw new Exception("图片过大");out.write(buffer,0,n);}
      }prepareReview(f,which,request);}catch(Exception e){deleteOwned(f);fail(request,"照片无法读取，请重新选择可打开的图片。");}
    });
  }
  private void beginPhotoReview(File f,int which){int request=++generation;busy=true;stage=which;screen=PHOTO_LOADING;render();worker.execute(()->prepareReview(f,which,request));}
  private void prepareReview(File f,int which,int request){
    try{
      final Bitmap preview=PhotoDecoder.decode(f,960,0);
      runOnUiThread(()->{
        if(closed || request!=generation){preview.recycle();deleteOwned(f);return;}
        discardDraft();draftFile=f;draftPreview=preview;draftTurns=0;stage=which;busy=false;screen=PHOTO_REVIEW;notice="";render();
      });
    }catch(Exception e){deleteOwned(f);fail(request,"照片无法读取，请重新拍摄或选择可打开的原图。");}
  }
  private void processPhoto(File f,int which,int turns){int request=++generation;busy=true;stage=which;screen=ANALYZING;render();worker.execute(()->inspect(f,which,request,turns));}
  private void inspect(File f,int which,int request,int turns){
    Bitmap b=null;Mat rgb=null;File heat=null;
    try{
      b=PhotoDecoder.decode(f,2400,turns);rgb=NoteVision.rgb(b);if(engine==null || !engine.ready())throw new Exception("离线资源暂不可用");
      if(which==0){
        String q=NoteVision.quality(rgb,engine.config.optJSONObject("quality"));if(q!=null){deleteOwned(f);fail(request,q);return;}
        String bounds;try{Mat full=NoteVision.rectify(rgb);full.release();bounds="照片清晰度检查通过，请核对面额、版本和取景。";}catch(IllegalArgumentException e){bounds="未能自动定位四边，请根据照片确认四个边角完整。";}
        final String checked=bounds;
        runOnUiThread(()->{if(closed || request!=generation){deleteOwned(f);return;}deleteOwned(frontFile);frontFile=f;frontTurns=turns;frontComplete=false;scopeConfirmed=false;geometry=checked;busy=false;screen=CONFIRM;notice="";render();});
      }else{
        ModelEngine.Analysis a;try{a=engine.analyze(rgb,"2015","collar");}catch(IllegalArgumentException e){a=new ModelEngine.Analysis(ModelEngine.Analysis.Kind.QUALITY,e.getMessage()+"。请参照衣领示例，正对拍摄并保持区域完整。",null);}
        if(a.heatmap!=null){try{heat=newPhoto();try(OutputStream out=new FileOutputStream(heat)){a.heatmap.compress(Bitmap.CompressFormat.PNG,100,out);}}finally{a.heatmap.recycle();}}
        final File savedHeat=heat;final ModelEngine.Analysis analysis=a;
        runOnUiThread(()->{if(closed || request!=generation){deleteOwned(f);deleteOwned(savedHeat);return;}deleteOwned(detailFile);deleteOwned(heatFile);detailFile=f;heatFile=savedHeat;resultKind=analysis.kind;resultDetail=analysis.status;busy=false;screen=RESULT;Arrays.fill(reviewed,false);render();});
      }
    }catch(Exception e){deleteOwned(f);deleteOwned(heat);fail(request,"暂时无法处理这张照片，请重拍或选择清晰原图。若反复失败，请重新打开应用。");}
    finally{if(rgb!=null)rgb.release();if(b!=null)b.recycle();}
  }
  private void fail(int request,String message){runOnUiThread(()->{if(closed || request!=generation)return;busy=false;notice=message;screen=ACQUIRE;render();});}
  private void cancelAnalysis(){generation++;busy=false;notice="已取消本次处理，可以重新提供照片。";screen=ACQUIRE;render();}
  private void resetFlow(){generation++;busy=false;external=false;discardDraft();deleteOwned(frontFile);deleteOwned(detailFile);deleteOwned(heatFile);deleteOwned(pendingFile);frontFile=detailFile=heatFile=pendingFile=null;frontTurns=0;frontComplete=scopeConfirmed=false;stage=0;notice="";Arrays.fill(reviewed,false);screen=HOME;render();}
  private void back(){
    if(external)return;
    switch(screen){case HOME:finish();return;case METHOD:resetFlow();return;case ACQUIRE:screen=stage==1 && frontFile!=null?CONFIRM:METHOD;break;case CONFIRM:stage=0;screen=ACQUIRE;break;case PHOTO_REVIEW:discardDraft();screen=ACQUIRE;break;case PHOTO_LOADING:case ANALYZING:cancelAnalysis();return;case RESULT:retakeDetail();return;case REVIEW:screen=reviewReturn;break;case COMPLETE:screen=REVIEW;break;}render();
  }
  private void deleteOwned(File f){if(f==null)return;try{if(f.getCanonicalFile().getParentFile().equals(new File(getCacheDir(),"system-capture").getCanonicalFile()) && f.getName().matches("shot-[A-Za-z0-9_-]+\\.jpg"))f.delete();}catch(Exception ignored){}}
  private File restoreFile(String name){if(name==null || !name.matches("shot-[A-Za-z0-9_-]+\\.jpg"))return null;File f=new File(new File(getCacheDir(),"system-capture"),name);return f.isFile()?f:null;}
  private void restore(Bundle b){
    if(b==null)return;screen=b.getInt("screen",HOME);if(screen<HOME || screen>PHOTO_LOADING)screen=HOME;stage=b.getInt("stage",0)==1?1:0;method=b.getInt("method",0)==1?1:0;
    frontFile=restoreFile(b.getString("front"));detailFile=restoreFile(b.getString("detail"));heatFile=restoreFile(b.getString("heat"));pendingFile=restoreFile(b.getString("pending"));external=b.getBoolean("external",false);externalStage=b.getInt("externalStage",0)==1?1:0;
    draftFile=restoreFile(b.getString("draft"));draftTurns=PhotoDecoder.normalize(b.getInt("draftTurns",0));frontTurns=PhotoDecoder.normalize(b.getInt("frontTurns",0));
    frontComplete=b.getBoolean("frontComplete");scopeConfirmed=b.getBoolean("scopeConfirmed");resultDetail=b.getString("resultDetail","");geometry=b.getString("geometry","");notice=b.getString("notice","");reviewReturn=b.getInt("reviewReturn",HOME)==RESULT?RESULT:HOME;
    try{resultKind=ModelEngine.Analysis.Kind.valueOf(b.getString("resultKind","UNAVAILABLE"));}catch(Exception ignored){}boolean[] checks=b.getBooleanArray("reviewed");if(checks!=null && checks.length==3)System.arraycopy(checks,0,reviewed,0,3);
    if(screen==ANALYZING || screen==PHOTO_LOADING){screen=ACQUIRE;notice="上次处理已中断，请重新提供照片。";}
    if(screen==PHOTO_REVIEW && (draftFile==null || draftFile.length()==0)){discardDraft();screen=ACQUIRE;notice="上次的照片已不可用，请重新提供。";}
    if((stage==1 || screen==CONFIRM) && frontFile==null){discardDraft();stage=0;screen=ACQUIRE;}
  }
  @Override protected void onSaveInstanceState(Bundle b){
    b.putInt("screen",screen);b.putInt("stage",stage);b.putInt("method",method);b.putInt("reviewReturn",reviewReturn);b.putInt("externalStage",externalStage);b.putBoolean("external",external);b.putBoolean("frontComplete",frontComplete);b.putBoolean("scopeConfirmed",scopeConfirmed);
    b.putString("draft",draftFile==null?null:draftFile.getName());b.putInt("draftTurns",draftTurns);b.putInt("frontTurns",frontTurns);
    b.putString("front",frontFile==null?null:frontFile.getName());b.putString("detail",detailFile==null?null:detailFile.getName());b.putString("heat",heatFile==null?null:heatFile.getName());b.putString("pending",pendingFile==null?null:pendingFile.getName());b.putString("resultKind",resultKind.name());b.putString("resultDetail",resultDetail);b.putString("notice",notice);b.putString("geometry",geometry);b.putBooleanArray("reviewed",reviewed);super.onSaveInstanceState(b);
  }
  @Override public void onDestroy(){closed=true;generation++;worker.execute(()->{if(engine!=null)engine.close();});worker.shutdown();super.onDestroy();}
}
