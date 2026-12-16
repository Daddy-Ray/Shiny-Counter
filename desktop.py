import engine as e
HATCH='宝石孵蛋'
GIFT='宝石定点领取刷闪'
def gba_frame(image):
    h,w=image.shape[:2]
    # DS Capture top screen: 256x192 with GBA pixels at (8,16).
    # Use fixed geometry only; never trim black tiles from a game scene.
    if abs(w*3-h*4)<=4:
        image=image[round(h/12):round(h*11/12),round(w/32):round(w*31/32)]
    return e.cv2.resize(image,(240,160))

def valid_wild_target(target):
    """Validate a grayscale enemy name selected on the 240x160 GBA frame."""
    if not isinstance(target,(list,tuple)) or len(target)!=5:
        return False
    x,y,w,h,data=target
    if not all(type(n) is int for n in (x,y,w,h)):
        return False
    if not (16<=x<=26 and 18<=y<=24 and 10<=w and 6<=h and x+w<=70 and y+h<=33):
        return False
    if not isinstance(data,str) or len(data)!=2*w*h:
        return False
    try:
        name=e.np.frombuffer(bytes.fromhex(data),e.np.uint8).reshape(h,w)
    except ValueError:
        return False
    # Reject empty panel backgrounds and isolated marks.
    ink=name.astype(float)<e.np.percentile(name,90)-45
    cols=e.np.flatnonzero(ink.any(0))
    return bool(ink.sum()>=12 and ink.mean()<.75 and cols[-1]-cols[0]>=8 and cols[0]<=7)

class WildDetector(e.Detector):
    def __init__(self,target=None):
        super().__init__()
        self.name=None
        self.matches=0
        if target is not None:
            if not valid_wild_target(target):
                raise ValueError('请重新框选完整的敌方名字')
            x,y,w,h,data=target
            self.name=e.np.frombuffer(bytes.fromhex(data),e.np.uint8).reshape(h,w)
            self.origin=x,y

    def matches_name(self,gray):
        cv2,np=e.cv2,e.np
        x,y=self.origin
        h,w=self.name.shape
        left,top=max(16,x-2),max(18,y-2)
        area=gray[top:min(33,y+h+2),left:min(70,x+w+2)]
        scores=cv2.matchTemplate(area,self.name,cv2.TM_CCOEFF_NORMED)
        _,score,_,(dx,dy)=cv2.minMaxLoc(scores)
        if score<.88:
            return False
        # A longer name can share the entire prefix. Allow room for a
        # gender symbol, but not another glyph beyond it before the level.
        right=left+dx+w
        tail=gray[top+dy:top+dy+h,right+9:68]
        return (tail<170).sum()<4

    def feed(self,image):
        cv2,np=e.cv2,e.np
        a=gba_frame(image)
        b,g,r=[v.astype(np.float32) for v in cv2.split(a)]
        # Emerald battle textbox: teal interior enclosed by a red frame.
        # Its position is stable across grass, cave and water battle backgrounds.
        teal=(b>65)&(g>65)&(r<155)&(g>r*1.12)
        red=(r>90)&(r>g*1.25)&(r>b*1.2)
        interior=teal[119:153,12:115].mean()
        border=red[110:117,8:230].mean()
        left=red[115:154,2:9].mean()
        frame=interior>.48 and border>.12 and left>.3
        scores=cv2.matchTemplate(a[8:55,3:120],self.panel,cv2.TM_SQDIFF_NORMED,mask=self.panel_mask)
        panel_score=float(np.nan_to_num(scores,nan=1,posinf=1,neginf=1).min())
        is_battle=frame and panel_score<.08
        # A textured full-height map rearms counting; black fades, battle
        # backgrounds and the horizontally opening encounter wipe do not.
        gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        texture=(cv2.Canny(gray,50,110)[:105]>0).mean()
        coverage=(gray>25).mean()
        # Even before the HP panel appears, a battle textbox blocks rearming.
        is_field=not frame and panel_score>.12 and texture>(.095 if abs(image.shape[1]*3-image.shape[0]*4)<=4 else .12) and coverage>.9 and (left<.15 or interior<.2)
        # Near cave boundaries much of the map is solid black. Confirm
        # local detail around the player before allowing a new encounter.
        if not frame and panel_score>.12 and .25<coverage<=.9 and texture>.03:
            centre=gray[61:97,104:136]
            is_field=centre.std()>18 and (cv2.Canny(centre,40,90)>0).mean()>.075
        if is_field:
            # The bag's item list has two nearly full-height borders and
            # a horizontal rim. Require aligned edges of consistent polarity
            # so that textured terrain can still rearm an encounter.
            def has_border(strip):
                delta=strip[:,3:].astype(np.int16)-strip[:,:-3]
                return (delta>18).mean(0).max()>.78 or (delta<-18).mean(0).max()>.78
            if (has_border(gray[12:148,101:117]) and has_border(gray[12:148,227:])
                    and (has_border(gray[:12,12:228].T) or has_border(gray[149:,12:228].T))):
                is_field=False
            # Party screen: split between the lead and the stacked slots,
            # with a full-width header and the bottom instruction box.
            split=gray[10:125,90:104].astype(np.int16)
            if (is_field and (np.abs(split[:,3:]-split[:,:-3])>15).mean(0).max()>.76
                    and has_border(gray[3:13,10:230].T)
                    and has_border(gray[124:138,10:230].T)
                    and has_border(gray[150:,10:230].T)):
                is_field=False
        self.last_features=dict(frame=bool(frame),panel_score=panel_score,field=bool(is_field),battle=bool(is_battle))
        self.field=self.field+1 if is_field else 0
        self.battle=self.battle+1 if is_battle else 0
        if self.field>=2: self.armed=True
        if self.name is not None:
            self.matches=self.matches+1 if self.armed and is_battle and self.matches_name(gray) else 0
            if self.matches<2:
                return False
        if self.battle>=2 and self.armed:
            self.armed=False; return True
        return False

class GiftDetector:
 def __init__(self):
  import base64
  self.tpl=e.cv2.imdecode(e.np.frombuffer(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAFYAAAANCAAAAAAWdMYfAAADDUlEQVQ4EX3B3U9TZxwH8O/veZ7TWnoKw0GittrSF3rqKAxkIFakZgJj8WLJst3sH1mW8OKiiV4tu1myZNm1l5YouggCnXOgJkYSLzRMo6LzBalsPYXTl/MbbWUyNft8yMJbBDOqCIytBDPKBDPeTTADEGQBAgCxjU2z3oCTYRPR9bomxTY2UXpHSLIATwaDYLxBMINmQ14BmiYLYuoBgI6wC6+MCq/G+/bOLYpb+i7ZHXTgFRrtGNKQytD8Lt8hnwNVhA0MeTYckjQyePDMipqnPItflwD4jXpG1Vhjo5hPHrl5D4K1uYEeNxhllDJD7Q5M5H5vd1Kk2QXGBjn+BCj1Go5vDz5cp5verxZMmSYLyOYB2Po2wcQMYKRrn/5D/LBtgTCdORRwYgMzaDgZ20n89+RMpHtxtS+iUCbGnwDgIf+JxP11WjD6Fkxxg/L4V7phZYffwTzSefj9U9GkB2L+wV+dhmNmGSi1BTQ5nOj+Leq7vFS6Gq4vtbTVoGK1AMj08qc/JaNCfDdkTGXVdbKwiY7tvfNRNtzsvOj+oOGUceTKbXE7WOhtdU49AzjQUpfKNUWGP+uZ2X21du7zmHBLVBEA89iX4/09ikYH9hdPP/+DLAhUMCY8Ge/F9oS+WvDoJ6P91xbFreTa877gehEA17qOH2iuP/usd/cvZse9Pa2K8Rrh6y9S/fs1MTKQmPwT18jCxDIBsOMt+YJw/BhL6CCcyUbinFc/h3pu1Bk6Ki68NGKu7MkDn4z1tSmuw2tEcmIlfnqwW8nhwd5vPu46QRbOPSUAHOxyi8v37WCLR0w/Xjf8jRrU9/7+guXRUEZj22o9Ss4eHbjw0CNR7AxpjAp17iUX2nxXlgZ951fjHeOP3iuQBbPIKNOVSN9tbtquyUuPYjsbFKBmVWsNGFWTT4kBCn9YnMkAdjRew6jQUhk71rQ9d8kbOx/Y05CbftFKFrZYK8KlQLki1ygAlCu4JTaZNirc0iwBYLdEFWVtQCeYRX3N1gVlbSYLWxGjghj/gxj/QYwKYpQR4x/6SSkBivZy6AAAAABJRU5ErkJggg=='),e.np.uint8),0)
  self.english=[e.cv2.imdecode(e.np.frombuffer(base64.b64decode(s),e.np.uint8),0) for s in ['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']]
  self.armed=False;self.frames=0
 def feed(self,image):
  cv,np=e.cv2,e.np
  a=gba_frame(image)
  b,g,r=cv.split(a.astype(np.float32))
  purple=((r>140)&(b>150)&(g<175)&(b>g+25))[:16,:87].mean()
  green=((g>110)&(g>r+12)&(g>b+6))[20:124,5:75].mean()
  white=(a[119:141,95:229].min(2)>185).mean()
  gold=((r>145)&(g>125)&(b<145)&(r>b+35))[:16,100:190].mean()
  lavender=((b>145)&(b>r+15)&(b>g+18))[20:124,5:75].mean()
  summary=white>.39 and ((purple>.27 and green>.19) or (gold>.32 and lavender>.19))
  self.frames=self.frames+1 if summary else 0
  if self.armed and self.frames>=2:
   self.armed=False;return True
  # English Ruby/Sapphire and Emerald use different first lines.
  if not self.armed and (a[120:135,15:135].min(2)>175).mean()>.42:
   line=cv.cvtColor(a[112:143,:159],cv.COLOR_BGR2GRAY)
   if any(cv.matchTemplate(line,t,cv.TM_CCOEFF_NORMED).max()>.65 for t in self.english):
    self.armed=True
  if (a[137:151,25:127].min(2)>180).mean()>.43:
   gray=cv.cvtColor(a,cv.COLOR_BGR2GRAY)
   score=cv.matchTemplate(gray[131:159,15:140],self.tpl,cv.TM_CCOEFF_NORMED).max()
   # Rapid dismissal can truncate the second half of the Japanese nickname prompt.
   prefix=cv.matchTemplate(gray[131:159,15:140],self.tpl[:,:42],cv.TM_CCOEFF_NORMED).max()
   if score>.60 or prefix>.72:self.armed=True
  if (a[8:100,10:230].min(2)>210).mean()>.96:self.armed=False
  return False
class HatchDetector:
 def __init__(self):
  self.ready=False;self.flash=False;self.locked=False;self.off=0;self.stable=0;self.changed=0
 def feed(self,image):
  np,cv=e.np,e.cv2
  a=gba_frame(image)
  if self.ready and (a[:100].min(2)>155).mean()>.8:
   self.flash=True;return False
  sky=(a[:40].max(2)<50).mean()>.9
  base=(a[85:93,82:103].min(2)>135).mean()>.7 and (a[85:93,138:157].min(2)>135).mean()>.7
  bar=a[122:150,20:105].astype(float)
  box=((bar[:,:,1]>bar[:,:,2]*1.13)&(bar[:,:,0]>85)).mean()>.48
  if not (sky and base and box):
   self.off+=1
   if self.off>=3:self.__init__()
   return False
  self.off=0
  if self.locked:return False
  center=a[47:83,94:146]
  if not self.ready:
   self.stable+=1
   if self.stable>=2:
    self.ref=center.copy();self.ready=True
   return False
  diff=(cv.absdiff(center,self.ref).max(2)>60).mean()
  self.changed=self.changed+1 if diff>.2 else 0
  if (self.flash and diff>.055) or self.changed>=3:
   self.locked=True;self.ready=False;return True
  return False
FR_WILD='火红叶绿野外遇敌'
FR_GIFT='火红叶绿定点领取刷闪'
def fr_templates():
 import base64
 return [e.cv2.imdecode(e.np.frombuffer(base64.b64decode(s),e.np.uint8),0) for s in ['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']]
FR_REF=fr_templates()
def fr_match(area,ref):
 return e.cv2.matchTemplate(area,ref,e.cv2.TM_CCOEFF_NORMED).max()
class FRWild:
 def __init__(self):
  self.armed=False;self.field=self.battle=0
 def feed(self,image):
  a=gba_frame(image);cv=e.cv2;gray=cv.cvtColor(a,cv.COLOR_BGR2GRAY)
  b,g,r=cv.split(a[122:151,13:116].astype(float))
  box=((b>r+24)&(g>r+18)&(r<105)).mean()>.55 and gray[113:121,12:112].mean(1).max()>145
  panel=fr_match(gray[25:50,26:114],FR_REF[0])>.61
  # The dark Rock Tunnel still shows the player in the centre.
  centre=gray[63:94,104:136]
  field=not box and not panel and centre.std()>14 and (cv.Canny(centre,35,75)>0).mean()>.09
  if field:
   # Both menus frame the full screen. The bag has a double separator
   # above its description; the party has stacked rows and a footer.
   strip=gray[:,8:232].astype(e.np.int16)
   lines=(e.np.abs(strip[2:]-strip[:-2])>13).mean(1)>.72
   bag=lines[107:118].sum()>=3
   party=lines[126:136].sum()>=2 and lines[49:76].sum()>=2
   if lines[:8].any() and lines[151:].any() and (bag or party):
    field=False
  self.field=((self.field<<1)|int(field))&7
  self.battle=self.battle+1 if box and panel else 0
  if self.field.bit_count()>=2:self.armed=True
  if self.armed and self.battle>=2:
   self.armed=False;return True
  return False
class FRGift:
 def __init__(self):
  import base64
  cv=e.cv2
  receipt=cv.imdecode(e.np.frombuffer(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAD8AAAAPCAAAAAB2TkiuAAACfUlEQVQoFaXBTUjTcRgH8O/z/DffUJdC6pzbdP7rEJ06dQ0slCCRlfmCpmkvWIEXKRgdpFOFmpFGIGQUQfRCRkrFVAi9GF0yBROn5Fs6XwqU/G3u9yTTQ9AtPx9S2BVS+G8S3BNDIfxNNIPwrwgRYVuECdt0w7l9pBAKY5vFyv2fKvYqAEYMh8NxjB1r972edY4H9O9IU4mL4hhbtK/apBD3dxsgtZkgB47Z/IGSyVcGYOY7Bj/UOgXhnynWcHCjJdf7wFaRTvN3eDWFkk55GALxVZmkaHlJYHyZz9+EbWSkJH11UQBJcA28P+8SfGtrcAUaOfvIk/qV1zdJTUUe12wCpkGA9lWbpCCaNvyzhXYRo2/UaxfBFp58U+gmUOBRuakCGw+dx5MsLZc8evrGZXsTJLksV0N8VSYpAPw8WJQOgP2jXjuieLzrtAMALXSWOiXYUQxzrrnO1DO+a+YUAKtHQxrLTFIA+MViUToA9o96M8ORWAA83lWcBYAWOksd460Z1U6Z7Kg1N6du1WdbGQABGDM8pADw2+m8HEPA/lGvo3fkigA82XU0eyPJQsFnhfQ0r6fSPXO3lA7Ot1emNp81CVEriTGkANByV7DMzsS9X4uy+obrALKo7s+Hhy46EJ6yZnxf76l0zbae6K613Ltgu33GJCELQV+tNUkBBFn8OHCoIA1L736Uxg/2EfYX2peHhguS3dBCrNfayt2RQOfJhPj2mqyhlwZgq3Ab+nqlSQpRq3NGahpkeTE149cMYCRnytpMciYhKjKe6BQ1kZSlJuJyQhMAKDaHZSwmm0KIIoIIABJhAiCawCLYwSIAi4ChwUIAIgSGJoVd+QMj9wqiyU9IfAAAAABJRU5ErkJggg=='),e.np.uint8),0)
  self.refs=[[cv.resize(t,None,fx=s,fy=s) for s in (1,.97,1.03,.94,1.06)] for t in [*FR_REF[1:],receipt]]
  self.stage='等待领取';self.misses=0;self.reset()
 def reset(self):
  self.pending=0;self.gap=10;self.seen=[];self.prev=None;self.stage='等待领取'
 def feed(self,image):
  gray=e.cv2.cvtColor(gba_frame(image),e.cv2.COLOR_BGR2GRAY)
  def matches(region,index,minimum):
   return any(fr_match(region,t)>minimum for t in self.refs[index])
  if gray[:100].mean()>235:
   self.reset();return False
  prompt=False
  if gray[120:150,20:160].mean()>165:
   lower=gray[129:160,:190]
   prompt=matches(lower,0,.62) or matches(gray[112:143,:220],1,.62) or matches(lower,4,.76)
  if prompt:
   if self.gap>=3:
    if not self.pending:self.seen=[]
    self.pending=min(6,self.pending+1)
    self.stage='待查看 '+str(self.pending)
   self.gap=0
  else:self.gap+=1
  header=gray[:26,:126]
  summary=gray[116:151,16:220].mean()>150 and (matches(header,2,.65) or matches(header,3,.65))
  if not summary or not self.pending:
   self.prev=None;return False
  memo=gray[114:150,10:225].copy()
  def same(a,b):return (e.cv2.absdiff(a,b)>35).mean()<.014
  stable=self.prev is not None and same(self.prev,memo)
  self.prev=memo
  if stable and not any(same(memo,m) for m in self.seen):
   self.seen.append(memo);self.pending-=1
   self.stage='已计数，待查看 '+str(self.pending);return True
  return False

from tkinter import *
from tkinter import ttk,messagebox as msg
from pathlib import Path
import queue,threading,time,os,sys,json,ctypes,uuid,base64,shutil
test='--selftest' in sys.argv
assets=bundle/'assets'
exec(compile((bundle/'src'/'i18n.py').read_text('utf8'),'i18n.py','exec'))
language_file=(rootdir/'testdata' if test else rootdir)/'language.txt'
try: language=language_file.read_text('utf8').strip()
except (OSError,UnicodeError): language='zh' if (rootdir/'data.json').exists() else 'en'
english=language!='zh' if not test else '--english-test' in sys.argv
def remember_language(code):
 tmp=language_file.with_suffix('.tmp')
 tmp.write_text(code,encoding='utf8')
 os.replace(tmp,language_file)
def tr(value):
 if not english:return value
 key=value.strip()
 return value.replace(key,EN[key]) if key in EN else value

exec(compile((bundle/'src'/'research.py').read_text('utf-8-sig'),'research.py','exec'))
legacy='3 · 宝石／火红叶绿'
GBA_DETECTORS={'宝石野外遇敌':WildDetector,HATCH:HatchDetector,GIFT:GiftDetector,FR_WILD:FRWild,FR_GIFT:FRGift}
GAMES[legacy]=dict.fromkeys(GBA_DETECTORS,'legacy')
for choices in GAMES.values():choices[CUSTOM]='custom'
if test: rootdir=rootdir/'testdata';rootdir.mkdir(exist_ok=True)
kernel=ctypes.windll.kernel32
mutex=kernel.CreateMutexW(None,False,'LocalShinyResearch095'+str(test))
if kernel.GetLastError()==183: msg.showinfo('ShinyCounter',tr('桌面版已运行，请切换到已有窗口。'));sys.exit()
db=rootdir/'data.json'
if not test and not language_file.exists():
 try:remember_language('en' if english else 'zh')
 except OSError as ex:msg.showwarning('Shiny Counter',str(ex))

tasks=json.loads(db.read_text('utf8')) if db.exists() else []
for t in tasks:
 upgrade_grass(t)
 if t.get('method')=='绿宝石孵蛋':t['method']=HATCH
 if t.get('method')=='绿宝石定点领取':t['method']=GIFT
 if t.get('method') in ('绿宝石野外遇敌','绿宝石野外遇敌（实验）'):t['method']='宝石野外遇敌'
for t in tasks:
 t['running']=False
 if t.get('rule')=='xy' and '欧米伽' in t.get('game',''):
  t['rule']='oras'
if db.exists(): shutil.copyfile(db,rootdir/'上次启动备份.json')
def save():
 tmp=db.with_suffix('.tmp');tmp.write_text(json.dumps(tasks,ensure_ascii=False,indent=2),'utf8');os.replace(tmp,db)
class Blob(ctypes.Structure):
 _fields_=[('size',ctypes.c_ulong),('data',ctypes.c_void_p)]
def crypt(raw,decode=False):
 buf=ctypes.create_string_buffer(raw);a=Blob(len(raw),ctypes.addressof(buf));b=Blob()
 fn=ctypes.windll.crypt32.CryptUnprotectData if decode else ctypes.windll.crypt32.CryptProtectData
 if not fn(ctypes.byref(a),None,None,None,None,1,ctypes.byref(b)):raise ctypes.WinError()
 try:return ctypes.string_at(b.data,b.size)
 finally:kernel.LocalFree(ctypes.c_void_p(b.data))
settings=rootdir/'obs.dat'
jobs=queue.Queue();events=queue.Queue();pending=set();sources=[];connected=False

def publish(t):
 inputs={x['inputName']:x for x in e.obs.call('GetInputList')['inputs']}
 previous=t.get('obsName','ShinyCounter '+t['id'][:8])
 item=inputs.get(previous,{})
 owned=e.text_kind_key(item.get('inputKind'))[0] and (not t.get('obsUuid') or item.get('inputUuid')==t['obsUuid'])
 base=t['name'];name=base;i=1
 if owned and t.get('obsTaskName')==base:
  e.obs.call('SetInputSettings',inputName=previous,inputSettings={'text':str(total_count(t))},overlay=True)
  return
 taken={n.casefold() for n in inputs if not (owned and n==previous)}
 taken.update(x['sceneName'].casefold() for x in e.obs.call('GetSceneList')['scenes'])
 while name.casefold() in taken:
  i+=1;name=f'{base} ({i})'
 text={'text':str(total_count(t))}
 if owned:
  if previous!=name:e.obs.call('SetInputName',inputName=previous,newInputName=name)
  t['obsName']=name
  e.obs.call('SetInputSettings',inputName=name,inputSettings=text,overlay=True)
 else:
  scene=e.obs.call('GetCurrentProgramScene')['currentProgramSceneName']
  item=e.obs.call('CreateInput',sceneName=scene,inputName=name,inputKind=e.text_input_kind(e.obs),inputSettings=text,sceneItemEnabled=True)
  t['obsName']=name
 t['obsTaskName']=base; t['obsUuid']=item.get('inputUuid')
 events.put(('mapped',None))

def capture_sources(obs):
 return [x['inputName'] for x in obs.call('GetInputList')['inputs']
         if (x.get('unversionedInputKind') or x.get('inputKind')) in ('window_capture','dshow_input')]

WILD='宝石野外遇敌'
def supports_wild_target(game,method):
    if game==legacy:
        return method in (WILD,FR_WILD)
    return (isinstance(method,str) and method.startswith('野外')
            and GAMES.get(game,{}).get(method) in ('gb','ds','bw','xy','oras','sm','lg','sw','bd'))

def wild_frame_size(game,method):
    if not supports_wild_target(game,method):
        raise ValueError('此玩法不支持指定精灵')
    if method==WILD:
        return 240,160
    rule=GAMES[game][method]
    return 360,{'gb':324,'legacy':240,'ds':270,'bw':270,'xy':216,'oras':216,'sm':216}.get(rule,202)

def wild_frame(image,game,method):
    """BGR preview and recognition share exactly one calibrated coordinate space."""
    size=wild_frame_size(game,method)
    if method==WILD:
        return gba_frame(image)
    if image.shape[1::-1]==size:
        return image
    return e.cv2.resize(image,size,interpolation=e.cv2.INTER_AREA)

def valid_encounter_target(game,method,target):
    if not supports_wild_target(game,method):
        return False
    if method==WILD:
        return valid_wild_target(target)
    if not isinstance(target,(tuple,list)) or len(target)!=5:
        return False
    x,y,w,h,data=target
    width,height=wild_frame_size(game,method)
    if not all(type(i) is int for i in (x,y,w,h)):
        return False
    if not (0<=x and 0<=y and 10<=w<=200 and 5<=h<=56 and x+w<=width and y+h<=height):
        return False
    if not isinstance(data,str) or len(data)!=w*h*2:
        return False
    try:
        name=e.np.frombuffer(bytes.fromhex(data),e.np.uint8).reshape(h,w)
    except ValueError:
        return False
    # Require strokes in both directions, not a blank panel or its border.
    edges=e.cv2.Canny(name,35,90)
    return bool(name.std()>10 and edges.any(0).sum()>=8 and edges.any(1).sum()>=4
                and (edges>0).sum()>=12)

def sample_wild_target(image,game,method,x,y,w,h):
    frame=wild_frame(image,game,method)
    if not all(type(i) is int for i in (x,y,w,h)) or not (0<=x<x+w<=frame.shape[1] and 0<=y<y+h<=frame.shape[0]):
        raise ValueError('请在游戏画面内框选名字')
    gray=e.cv2.cvtColor(frame[y:y+h,x:x+w],e.cv2.COLOR_BGR2GRAY)
    target=[x,y,w,h,gray.tobytes().hex()]
    if not valid_encounter_target(game,method,target):
        raise ValueError('请重新框选完整的敌方名字')
    return target

class EncounterTargetDetector:
    """Consume at most one name match per event from the original detector."""
    def __init__(self,base,game,method,target):
        if method==WILD or not valid_encounter_target(game,method,target):
            raise ValueError('请重新框选完整的敌方名字')
        self.base,self.game,self.method=base,game,method
        self.x,self.y,w,h,data=target
        self.name=e.np.frombuffer(bytes.fromhex(data),e.np.uint8).reshape(h,w)
        self.pending=self.streak=self.recent=0
        self.rule=GAMES[game][method]
        self.window={'gb':28,'sm':28,'bw':48}.get(self.rule,12)

    def feed(self,image):
        event=self.base.feed(image)
        frame=wild_frame(image,self.game,self.method)
        if frame.mean()<12:
            self.pending=self.streak=self.recent=0
            return False
        ready=getattr(self.base,'armed',False) or getattr(self.base,'ready',False)
        if event:
            self.pending=self.window
        elif self.rule=='bw' and self.base.clear:
            # Allow the animated name to settle only while the same HP
            # panel persists. Never carry a match across a missing panel.
            self.streak=self.recent=0
            self.pending=0 if self.base.clear>=2 else max(0,self.pending-1)
            return False
        elif ready and (self.rule!='gb' or self.base.visible):
            # VC intro disappears before the name is shown. Its absence
            # alone can rearm the base; a new intro closes the old window.
            self.pending=0
        if not self.pending and not ready:
            self.streak=self.recent=0
            return False
        h,w=self.name.shape
        x,y=self.x,self.y
        cv=e.cv2
        roi=frame[max(0,y-2):y+h+2,max(0,x-2):x+w+2]
        gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
        scores=cv.matchTemplate(gray,self.name,cv.TM_CCOEFF_NORMED)
        score=scores.max()
        matched=score>=.9
        if (self.rule=='bw' and self.base.visible and .82<=score<.9
                and h>=10 and w>=20):
            # The sliding HP panel changes the margins of a name selection.
            # Confirm the strokes at the SAME offset, never a second search.
            dx,dy=cv.minMaxLoc(scores)[3]
            inset=min(3,h//5)
            def strokes(tile):
                return cv.GaussianBlur(tile,(3,3),.85)[inset:-inset,inset:-inset]
            ref=strokes(self.name)
            sample=strokes(gray[dy:dy+h,dx:dx+w])
            matched=(ref.std()>10 and sample.std()>10 and
                     cv.matchTemplate(sample,ref,cv.TM_CCOEFF_NORMED)[0,0]>=.92)
        self.streak=self.streak+1 if matched else 0
        # Keep two confirmed samples for up to two frames before entry.
        self.recent=3 if self.streak>=2 else max(0,self.recent-1)
        if self.pending and self.recent:
            self.pending=self.streak=self.recent=0
            return True
        self.pending=max(0,self.pending-1)
        return False

def make_wild_detector(t):
    game,method,target=t.get('game',legacy),t.get('method'),t.get('wildTarget')
    if not valid_encounter_target(game,method,target) or t.get('rule','legacy')!=GAMES[game][method]:
        raise ValueError('请重新框选完整的敌方名字')
    if method==WILD:
        return WildDetector(target)
    base=FRWild() if method==FR_WILD else ResearchDetector(t)
    return EncounterTargetDetector(base,game,method,target)

def targeted(t):
 return (supports_wild_target(t.get('game',legacy),t.get('method'))
         and (t.get('wildOnly',False) is not False or 'wildTarget' in t))

def check_target(t):
 game,method=t.get('game',legacy),t.get('method')
 if targeted(t) and (not valid_encounter_target(game,method,t.get('wildTarget'))
                     or t.get('rule','legacy')!=GAMES[game][method]):
  notice(tr('需要重新采集'),(f"Edit “{t['name']}” and recapture the full opponent name before starting." if english else f"请编辑「{t['name']}」，重新框选敌方名字后再开始。"))
  return False
 return True

def worker():
 active={};last=0
 while True:
  try:
   try:op,t=jobs.get(timeout=.04)
   except queue.Empty:op=None
   if op=='connect':
    if e.obs:e.obs.s.close()
    e.obs=e.OBS(*t);active.clear()
    events.put(('connected',capture_sources(e.obs)))
   elif op=='sample':
    source,callback=t
    try:
     raw=e.obs.call('GetSourceScreenshot',sourceName=source,imageFormat='png',imageWidth=360)['imageData']
     im=e.cv2.imdecode(e.np.frombuffer(base64.b64decode(raw.split(',',1)[1]),e.np.uint8),1)
     events.put(('sample',(callback,im)))
    except Exception:events.put(('sample',(callback,None)))
   elif op=='start':
    detector=GBA_DETECTORS.get(t.get('method'),WildDetector)
    if targeted(t):
     detector=lambda:make_wild_detector(t)
    elif t.get('rule','legacy')!='legacy':detector=lambda:ResearchDetector(t)
    bounds=[tuple(calibrations[calkey(gameof(t),s)]) for s in t['sources']]
    publish(t);active[t['id']]=(t,[detector() for s in t['sources']],bounds);events.put(('started',t))
   elif op=='pause':
    active.pop(t['id'],None);events.put(('paused',t))
   elif op=='publish':publish(t)
   if time.monotonic()-last<.25 or not jobs.empty():continue
   last=time.monotonic()
   for t,ds,bounds in active.values():
    for i,s in enumerate(t['sources']):
     if not jobs.empty():break
     raw=e.obs.call('GetSourceScreenshot',sourceName=s,imageFormat='png',imageWidth=360)['imageData']
     im=e.cv2.imdecode(e.np.frombuffer(base64.b64decode(raw.split(',',1)[1]),e.np.uint8),1)
     hit=ds[i].feed(calibrated(im,s,t.get('generation',3),gameof(t),bounds[i]))
     if hit:events.put(('hit',(t,i,getattr(ds[i],'group_size',1))))
     if isinstance(ds[i],FRGift):
      d=ds[i];d.misses+=1
      if d.stage!=getattr(d,'logged',None) or d.misses>=60:
       try:
        log=rootdir/'火叶领取诊断.log'
        if log.exists() and log.stat().st_size>500000:log.replace(rootdir/'火叶领取诊断.old')
        with log.open('a',encoding='utf8') as out:print(time.strftime('%Y-%m-%d %H:%M:%S'),t['id'][:8],i+1,im.shape[:2],d.stage,file=out)
       except OSError:pass
       d.logged=d.stage;d.misses=0
  except e.TextSourceUnavailable as ex:
   active.pop(t['id'],None)
   events.put(('text_unavailable',(t,str(ex))))
  except Exception as ex:
   active.clear();events.put(('offline' if isinstance(ex,OSError) else 'error',str(ex)))

app=Tk();app.title('Shiny Counter   ·   0.10.0-beta.7');app.geometry('880x670');app.minsize(760,510)

pref=rootdir/'theme.txt'
light=True
app.option_add('*Font','{Microsoft YaHei UI} 10')
style=ttk.Style();style.theme_use('clam')
skins={}
def tile(key,fill):
 if key not in skins:skins[key]=PhotoImage(width=22,height=22)
 img=skins[key]
 img.put(card if key.startswith('Card.') else bg,to=(0,0,22,22))
 for y in range(22):
  inset=[5,3,2,1,1,0][min(y,21-y,5)]
  img.put(fill,to=(inset,y,22-inset,y+1))
 return img
def theme():
 global bg,card,line,fg,dim,highlight
 if light:
  bg,card,line,fg,dim,highlight='#f5f5f5','#ffffff','#cccccc','#191919','#585858','#252525'
  fill,hover,down,accent,over,pressed='#e6e6e6','#d9d9d9','#cacaca','#252525','#424242','#111111'
 else:
  bg,card,line,fg,dim,highlight='#101a2b','#1c2a40','#49617e','#f4f8ff','#b6c7df','#ffda80'
  fill,hover,down,accent,over,pressed='#273851','#364e6e','#172439',highlight,'#ffe8ac','#e9b958'
 app.configure(bg=bg);app.option_add('*Toplevel.background',bg)
 app.option_add('*TCombobox*Listbox.background',card);app.option_add('*TCombobox*Listbox.foreground',fg)
 style.configure('.',background=bg,foreground=fg,font=('Microsoft YaHei UI',10),bordercolor=line,arrowcolor=dim)
 buttons=[('TButton',fill,hover,down,fg),('Go.TButton',accent,over,pressed,'white' if light else '#2a210f')]
 for tag,normal,hot,push,ink in buttons+[('Card.'+name,*args) for name,*args in buttons]:
  fresh=tag not in skins
  normalimg=tile(tag,normal)
  hotimg=tile(tag+'hot',hot)
  pushimg=tile(tag+'push',push)
  off=tile(tag+'off',card)
  if fresh:
   style.element_create(tag+'.skin','image',normalimg,('disabled',off),('pressed',pushimg),('active',hotimg),('focus',hotimg),border=8,sticky='nswe')
   style.layout(tag,[(tag+'.skin',dict(sticky='nswe',children=[('Button.padding',dict(sticky='nswe',children=[('Button.label',dict(sticky='nswe'))]))]))])
  style.configure(tag,foreground=ink,padding=(10,7,10,7),anchor=CENTER)
  style.map(tag,background=[('active',card if tag.startswith('Card.') else bg)],foreground=[('disabled',dim)],padding=[('pressed',(10,8,10,6))])
 style.map('TCheckbutton',background=[('active',hover)])
 style.configure('Vertical.TScrollbar',background=line,troughcolor=bg,lightcolor=line,darkcolor=line,bordercolor=bg,width=9,arrowsize=9,gripcount=0)
 style.configure('Vertical.Scrollbar.thumb',width=9)
 style.layout('Vertical.TScrollbar',[('Vertical.Scrollbar.trough',dict(sticky='ns',children=[('Vertical.Scrollbar.thumb',dict(expand=True,sticky='nswe'))]))])
 style.map('Vertical.TScrollbar',background=[('pressed',highlight),('active',dim)])
 for widget in ('TEntry','TCombobox','Treeview'):
  style.configure(widget,fieldbackground=card,background=card,foreground=fg,insertcolor=fg,rowheight=36,lightcolor=card,darkcolor=card,padding=4)
  style.map(widget,fieldbackground=[('readonly',card)],background=[('selected',accent),('active',hover)],foreground=[('selected','white' if light else bg),('readonly',fg)],bordercolor=[('focus',highlight),('active',highlight)])
 style.configure('Treeview.Heading',background=line,padding=6)
 style.map('Treeview.Heading',background=[('active',hover)])
theme()

def btn(p,label,fn,go=False,side=LEFT):
 prefix='Card.' if isinstance(p,Frame) else ''
 b=ttk.Button(p,cursor="hand2",text=label,command=fn,style=prefix+('Go.TButton' if go else 'TButton'),width=0)
 b.pack(side=side,padx=4);return b
def row(p):
 f=ttk.Frame(p);f.pack(fill=X,padx=16,pady=8);return f
bar=row(app);state=StringVar(value=tr('未连接 OBS'))

charm=PhotoImage(file=str(assets/'counter.png'))
app.iconphoto(True,charm)
logo=charm
ttk.Label(bar,image=logo).pack(side=LEFT)

ttk.Label(bar,text=' Shiny Counter  ',font=('Segoe UI',14,'bold')).pack(side=LEFT)
status=ttk.Label(bar,textvariable=state,foreground=dim);status.pack(side=LEFT)
top=BooleanVar()

retry_id=None
credentials=None
def retry_obs():
 global retry_id
 retry_id=None
 if credentials and not connected:connect(*credentials)
def connect(port,pw):
 global connected,credentials,retry_id
 if retry_id is not None:app.after_cancel(retry_id);retry_id=None
 credentials=(port,pw)
 connected=False;state.set(tr('连接中…'));jobs.put(('connect',(port,pw)))
# Pages stay inside the existing Tk window. Keep previous forms alive on back.
pages=[]
def back(*args):
 if pages:
  page=pages.pop()
  target=page.previous
  page.destroy()
  if pages:pages[-1].grab_set()
  if target and target.winfo_exists():target.focus_set()
  else:app.focus_set()
 return 'break'
def page(title):
 layer=Frame(app,bg=bg,highlightthickness=1,highlightbackground=line,bd=4)
 layer.previous=app.focus_get()
 pages.append(layer)
 layer.offset=14
 def position():
  wide=title in tuple(map(tr,('校准画面','编辑任务','新建任务','自选特征','导出记录','框选敌方名字')))
  width=670 if wide else 486
  height=560 if wide or title==tr('选择闪光头像') else 340 if title==tr('连接本机 OBS') else 302
  layer.place(relx=.5,rely=.5,anchor=CENTER,y=layer.offset,width=min(width,max(1,app.winfo_width()-32)),height=min(height,max(1,app.winfo_height()-42)))
 layer.position=position
 position()
 def animate():
  elapsed=min(1,(time.monotonic()-started)/.16)
  layer.offset=round(14*(1-elapsed)**3)
  position()
  if elapsed<1:layer.after(15,animate)
 started=time.monotonic()
 if test:layer.offset=0;position()
 else:layer.after(15,animate)
 layer.lift();layer.grab_set()
 head=row(layer)
 previous=btn(head,tr('‹  返回'),back)
 ttk.Label(head,text='  '+title,font=('Microsoft YaHei UI',15,'bold')).pack(side=LEFT)
 ttk.Separator(layer).pack(fill=X)
 foot=row(layer);foot.pack_configure(side=BOTTOM)
 ttk.Separator(layer).pack(side=BOTTOM,fill=X)
 rail=ttk.Scrollbar(layer);rail.pack(side=RIGHT,fill=Y)
 area=Canvas(layer,bg=bg,highlightthickness=0,yscrollcommand=rail.set)
 rail.configure(command=area.yview)
 area.pack(fill=BOTH,expand=True)
 form=ttk.Frame(area)
 form.footer=foot
 layer.area=area
 layer.form=form
 layer.previousButton=previous
 item=area.create_window(0,10,window=form,anchor=N)
 def resize(*args):
  area.coords(item,area.winfo_width()//2,10)
  area.itemconfigure(item,width=max(1,min(620,area.winfo_width())))
  area.configure(scrollregion=(0,0,area.winfo_width(),form.winfo_reqheight()+20))
 area.bind('<Configure>',resize);form.bind('<Configure>',resize)
 previous.focus_set()
 return form
def wheel(a):
 if pages:
  layer=pages[-1]
  if isinstance(a.widget,ttk.Treeview):return
  if layer.form.winfo_reqheight()+20>layer.area.winfo_height():layer.area.yview_scroll(-int(a.delta/120),'units')
 elif not archive and stack.winfo_height()>cv.winfo_height():cv.yview_scroll(-int(a.delta/120),'units')
def focus_page(a):
 if not pages or a.widget==app:return
 layer=pages[-1]
 if not str(a.widget).startswith(str(layer)+'.'):
  layer.previousButton.focus_set()
 elif str(a.widget).startswith(str(layer.form)+'.'):
  area=layer.area
  y=a.widget.winfo_rooty()-area.winfo_rooty()
  if y<0 or y+a.widget.winfo_height()>area.winfo_height():
   area.yview_moveto(max(0,area.canvasy(y)-50)/(layer.form.winfo_reqheight()+20))
def reposition(event):
 if event.widget==app:
  for panel in pages:panel.position()
app.bind('<Configure>',reposition,add='+')
app.bind('<FocusIn>',focus_page)
app.bind('<Escape>',back)
def notice(title,text,confirm=None,**kw):
 form=page(title)
 ttk.Label(row(form),text=text,wraplength=408,justify=LEFT).pack(anchor=W)
 def accept():
  back()
  if confirm:confirm()
 btn(form.footer,tr('确认') if confirm else tr('知道了'),accept,True,RIGHT)
def config():
 if pending or any(t['running'] for t in tasks):return notice(tr('连接'),tr('请先暂停所有任务'))
 w=page(tr('连接本机 OBS'))
 saved=credentials or (4455,'')
 port=StringVar(value=str(saved[0]));pw=StringVar(value=saved[1]);remember=BooleanVar(value=settings.exists() or not credentials)
 for label,v in [(tr('端口'),port),(tr('密码'),pw)]:
  f=row(w);ttk.Label(f,text=label).pack(side=LEFT);ttk.Entry(f,textvariable=v,show='*' if v==pw else '').pack(side=LEFT)
 ttk.Checkbutton(row(w),text=tr('用 Windows 加密保存，下次自动连接'),variable=remember).pack()
 def submit():
  if not port.get().isdecimal() or len(port.get())>5 or not 1<=int(port.get())<=65535:return notice(tr('端口有误'),tr('请输入 1 至 65535 之间的端口号。'))
  args=(int(port.get()),pw.get())
  if remember.get():
   tmp=settings.with_suffix('.tmp')
   tmp.write_bytes(crypt(json.dumps(args).encode()));os.replace(tmp,settings)
  elif settings.exists():settings.unlink()
  back();connect(*args)
 btn(w.footer,tr('连接并刷新来源'),submit,True)

def switch_language():
 def apply():
  try:remember_language('zh' if english else 'en')
  except OSError as ex:return notice(tr('保存失败'),str(ex))
  notice('Language / 语言','Restart Shiny Counter to apply. 请重启计数器以切换语言。')
 notice('Language / 语言','下次启动时使用简体中文？' if english else 'Use English next time you open Shiny Counter?',apply)
btn(bar,'简体中文' if english else 'English',switch_language,side=RIGHT)
btn(bar,tr('⚙ 连接设置'),config,side=RIGHT)
ttk.Checkbutton(bar,text=tr('窗口置顶'),variable=top,command=lambda:app.attributes('-topmost',top.get())).pack(side=RIGHT,padx=12)
nav=row(app)

sheet=e.cv2.imdecode(e.np.fromfile(str(assets/'forest.png'),dtype=e.np.uint8),1)
scene=Canvas(app,height=112,bg=bg,highlightthickness=0);scene.pack(side=BOTTOM,fill=X)
def forest(ev=None):
 w=max(1,scene.winfo_width());h=max(1,scene.winfo_height())
 mid=len(sheet)//2
 strip=sheet[:mid-1] if light else sheet[mid+1:]
 frame=e.cv2.resize(strip,(w,h),interpolation=e.cv2.INTER_AREA)
 # Smoothly reveal the panorama while keeping the foreground grass fully visible.
 alpha=e.np.linspace(0,1,h,dtype=e.np.float32)[:,None,None]
 alpha=e.np.minimum(alpha/0.76,1)
 alpha=alpha*alpha*(3-2*alpha)
 base=e.np.array(list(bytes.fromhex(bg[1:]))[::-1],dtype=e.np.float32)
 frame=e.np.rint(base+(frame-base)*alpha).astype(e.np.uint8)
 scene.img=PhotoImage(data=base64.b64encode(e.cv2.imencode('.png',frame)[1]))
 scene.delete('all');scene.create_image(0,0,image=scene.img,anchor=NW)
def flip():
 global light
 light=not light;theme()

 mode.configure(text=tr('☾ 深色') if light else tr('☀ 浅色'))
 for w in (cv,stack,scene):w.configure(bg=bg)
 hint.configure(foreground=dim)
 refresh();forest()
mode=btn(bar,tr('☾ 深色') if light else tr('☀ 浅色'),flip,side=RIGHT)
mode.pack_configure(before=status)
status.pack_configure(fill=X,expand=True)


scene.bind('<Configure>',forest)
bottom=row(app);bottom.pack_configure(side=BOTTOM)
body=ttk.Frame(app);body.pack(fill=BOTH,expand=True,padx=16)
cv=Canvas(body,highlightthickness=0,bg=bg)
scroll=ttk.Scrollbar(body,command=cv.yview);scroll.pack(side=RIGHT,fill=Y)
cv.configure(yscrollcommand=scroll.set);cv.pack(fill=BOTH,expand=True)
stack=Frame(cv,bg=bg);window=cv.create_window(0,0,window=stack,anchor=NW)
cv.bind('<Configure>',lambda a:cv.itemconfigure(window,width=a.width))
stack.bind('<Configure>',lambda a:cv.configure(scrollregion=cv.bbox('all')))
history=ttk.Frame(app)
v=ttk.Treeview(history,columns=('name','count','method','input'),show='headings',selectmode='extended')
for col,label,width in zip(v['columns'],[tr('任务名'),tr('总数'),tr('刷闪方式'),tr('采集来源')],[145,65,325,165] if english else [165,90,220,230]):
 v.heading(col,text=label);v.column(col,width=width,minwidth=55)
hs=ttk.Scrollbar(history,command=v.yview);hs.pack(side=RIGHT,fill=Y);v.configure(yscrollcommand=hs.set);v.pack(fill=BOTH,expand=True)
archive=False;selected=None;expanded=set();pics={};widgets={}
cn_names=json.loads((assets/'names.json').read_text('utf8'))
names=NAMES_EN if english else cn_names
ball=PhotoImage(file=str(assets/'ball.png')).zoom(3)
egg=PhotoImage(file=str(assets/'egg.png'))
keycolor=egg.get(0,0)
for y in range(egg.height()):
 for x in range(egg.width()):
  if egg.get(x,y)==keycolor:egg.transparency_set(x,y,True)
pics.update({'0':ball,'000':ball,'egg':egg.zoom(2)})
options=[tr('000  精灵球'),tr('蛋')]+[f'{int(i):03}  {n}' for i,n in names.items()]
def sprite(t):
 return t.get('sprite') or next((i for i,n in cn_names.items() if n in t['name']), '380' if t['name']=='妹妹' else '000')
def choose(t,i=0):
 global selected
 selected=(t,i)
 for key,(frame,*_) in widgets.items():frame.configure(highlightbackground=(highlight if light else '#bda368') if key==t['id'] else line)
def current():
 return selected[0] if selected and not archive else None
def adjust(n):
 if current():change(*selected,n)
def switch(old=False):
 global archive
 archive=old
 body.pack_forget();history.pack_forget()
 (history if old else body).pack(fill=BOTH,expand=True,padx=16)
 for i,b in enumerate((live,past)):b.configure(style='Go.TButton' if i==old else 'TButton')
 action.configure(text=tr('删除选中记录') if old else tr('＋ 新建任务'),command=remove if old else edit)
 refresh()
def remove():
 ids=set(v.selection())
 if not ids:return notice(tr('历史记录'),tr('请先选择记录，可按 Ctrl 或 Shift 多选。'))
 def delete():
  tasks[:]=[t for t in tasks if not (t['ended'] and t['id'] in ids)]
  save();refresh()
 notice(tr('删除历史记录'),(f'Delete {len(ids)} selected records? This cannot be undone. OBS sources will be kept.' if english else f'确定删除选中的 {len(ids)} 条历史记录？此操作无法撤销。OBS 来源将保留。'),delete)
def fold(t):
 choose(t);key=t['id']
 if key in expanded:expanded.remove(key)
 else:expanded.add(key)
 refresh()
def menu(t,b):
 choose(t)
 form=page(t['name'])
 if t['running'] or t['id'] in pending:
  ttk.Label(row(form),text=tr('请先暂停任务，再编辑或结束统计。')).pack(anchor=W)
  return
 btn(row(form),tr('编辑任务和头像'),lambda:(back(),edit(t)),True)
 btn(row(form),tr('结束统计'),lambda:(back(),end()))
def label(p,text,size=10,color=fg,bold=False):
 return Label(p,text=text,font=('Microsoft YaHei UI',size,'bold' if bold else 'normal'),fg=color,bg=card)
def lane_text(t,i):
 if t.get('rule')=='bw_grass':return (f"{t['counts'][i]} battles · Doubles: {t['doubles'][i]}" if english else f"{t['counts'][i]} 轮 · 双打 {t['doubles'][i]} 轮")
 return t['counts'][i]

def lane(p,t,i):
 Frame(p,height=1,bg=line).pack(fill=X,padx=15)
 f=Frame(p,bg=card);f.pack(fill=X,padx=14,pady=6)
 def modify(n):
  choose(t,i);change(t,i,n)
 btn(f,'＋',lambda:modify(1),side=RIGHT);btn(f,'−',lambda:modify(-1),side=RIGHT)
 num=label(f,lane_text(t,i),11 if t.get('rule')=='bw_grass' else 14,fg,True);num.pack(side=RIGHT,padx=15)
 num.configure(cursor='hand2');num.bind('<Button-1>',lambda a:modify(None))
 src=label(f,'▣   '+t['sources'][i],11,highlight if selected==(t,i) else fg,True)
 src.pack(side=LEFT);src.bind('<Button-1>',lambda a:(choose(t,i),refresh()))
 label(f,'  │  '+(tr('监测中') if t['running'] else tr('已暂停')),10,dim).pack(side=LEFT)
 return num

def draw(t):
 key=t['id'];on=t['running'];busy=key in pending
 frame=Frame(stack,bg=card,highlightthickness=1,highlightbackground=line)
 frame.pack(fill=X,pady=6)
 f=Frame(frame,bg=card);f.pack(fill=X,padx=10,pady=6)
 more=btn(f,'•••',lambda:menu(t,more),side=RIGHT)
 def start():
  choose(t)
  if not on:expanded.add(key)
  toggle(t)
 run=btn(f,(tr('暂停中…') if on else tr('启动中…')) if busy else tr('Ⅱ  暂停') if on else tr('▶  开始'),start,not on,RIGHT)
 if busy:run.configure(state=DISABLED)
 label(f,tr('●  运行中') if on else tr('●  已暂停'),10,highlight if on else dim).pack(side=RIGHT,padx=12)
 total=label(f,total_count(t),27,fg,True);total.pack(side=RIGHT,padx=22)
 icon=sprite(t)
 if icon not in pics:pics[icon]=PhotoImage(file=str(assets/(icon+'.png')))
 pic=Label(f,image=pics[icon],width=96,height=96,bg=card)
 pic.pack(side=LEFT)
 info=Frame(f,bg=card);info.pack(side=LEFT,fill=X,expand=True)
 title=label(info,('▾  ' if key in expanded else '▸  ')+t['name'],15,fg,True);title.pack(anchor=W)
 method=label(info,tr(t.get('game',legacy))+'  ·  '+str(len(t['sources']))+(' screen' if english and len(t['sources'])==1 else tr(' 路')),9,dim);method.pack(anchor=W)
 desc=label(info,tr(t.get('method',WILD))+(tr(' · 仅指定精灵') if targeted(t) else ''),9,dim);desc.configure(wraplength=300 if english else 0);desc.pack(anchor=W)
 frame.rounds=desc
 if t.get('rule')=='bw_grass':desc.configure(text=(f"Dark grass · {sum(t['counts'])} battles · {sum(t['doubles'])} doubles" if english else grass_summary(t)))
 if t.get('rule')=='horde':desc.configure(text=(f"Hordes · {sum(t['counts'])} × 5" if english else f"群战  ·  {sum(t['counts'])} 轮 × 5"))
 for w in (pic,info,title,method):
  w.configure(cursor='hand2');w.bind('<Button-1>',lambda a:fold(t))
 nums=[lane(frame,t,i) for i in range(len(t['sources']))] if key in expanded else []
 widgets[key]=(frame,run,total,nums)
def refresh():
 global selected
 status.configure(foreground=highlight if connected else dim)
 for w in stack.winfo_children():w.destroy()
 widgets.clear()
 active=[t for t in reversed(tasks) if not t['ended']]
 if not selected or selected[0] not in active:selected=(active[0],0) if active else None
 for t in active:draw(t)
 if selected:choose(*selected)
 else:ttk.Label(stack,text=tr('点击「＋ 新建任务」开始刷闪'),foreground=dim).pack(pady=65)
 ids={t['id'] for t in tasks if t['ended']}
 for key in set(v.get_children())-ids:v.delete(key)
 for t in tasks:
  if t['ended'] and not v.exists(t['id']):v.insert('',0,t['id'],values=(t['name'],total_count(t),tr(t.get('method',WILD)),' / '.join(t['sources'])))

def toggle(t):
 if not t or t['ended'] or t['id'] in pending:return
 if not connected:return config()
 if not t['running']:
  if not check_target(t):return
  for other in tasks:
   if other is t or other['ended'] or not (other['running'] or other['id'] in pending):continue
   shared=set(t['sources']).intersection(other['sources'])
   if shared:return notice(tr('来源正在使用'),(f"Pause “{other['name']}” before starting “{t['name']}”.\nShared sources: {', '.join(sorted(shared))}" if english else f"请先暂停「{other['name']}」，再启动「{t['name']}」。\n共用来源：{'、'.join(sorted(shared))}"))
  if missing(gameof(t),t['sources'],lambda:toggle(t)):return
 pending.add(t['id']);jobs.put(('pause' if t['running'] else 'start',t));refresh()
def change(t,i,n,double_delta=0):
 if not t or t['ended']:return
 if n is None:
  form=page(tr('设置轮数'))
  ttk.Label(row(form),text=t['name']+'  /  '+t['sources'][i]).pack(anchor=W)
  value=StringVar(value=str(t['counts'][i]))
  entry=ttk.Entry(row(form),textvariable=value);entry.pack(anchor=W);entry.focus_set();entry.selection_range(0,END)
  initial=t['counts'][i]
  grass=t.get('rule')=='bw_grass'
  if grass:
   initial_double=t['doubles'][i]
   extra=StringVar(value=str(initial_double))
   f=row(form);ttk.Label(f,text=tr('其中双打轮数  ')).pack(side=LEFT)
   second=ttk.Entry(f,textvariable=extra,width=12);second.pack(side=LEFT)
  def apply_count(*args):
   raw=value.get().strip()
   if not raw.isdecimal() or len(raw)>15:return notice(tr('轮数有误'),tr('请输入非负整数。'))
   delta=0
   if grass:
    val=extra.get().strip()
    if not val.isdecimal() or len(val)>15 or int(val)>int(raw):
     return notice(tr('双打轮数有误'),tr('双打轮数必须在 0 和总轮数之间。'))
    delta=int(val)-initial_double
   back();change(t,i,int(raw)-initial,delta)
  if grass:second.bind('<Return>',apply_count)
  entry.bind('<Return>',apply_count)
  btn(form.footer,tr('保存轮数'),apply_count,True)
  return
 else:n=max(0,t['counts'][i]+n)
 if t.get('rule')=='bw_grass':
  t['doubles'][i]=min(n,max(0,t['doubles'][i]+double_delta))
 t['counts'][i]=n;save()
 if t['id'] in widgets:
  _,_,total,nums=widgets[t['id']]
  total.configure(text=total_count(t))
  if t.get('rule')=='horde':widgets[t['id']][0].rounds.configure(text=(f"Hordes · {sum(t['counts'])} × 5" if english else f"群战  ·  {sum(t['counts'])} 轮 × 5"))
  if t.get('rule')=='bw_grass':widgets[t['id']][0].rounds.configure(text=(f"Dark grass · {sum(t['counts'])} battles · {sum(t['doubles'])} doubles" if english else grass_summary(t)))
  if nums:nums[i].configure(text=lane_text(t,i))
 if connected:jobs.put(('publish',t))
calfile=rootdir/'calibration-v2.json'
def calkey(game,source):
 return json.dumps([game,source],ensure_ascii=False)
def gameof(t):return t.get('game',legacy)
def missing(game,ss,done):
 for source in ss:
  if source and calkey(game,source) not in calibrations:
   calibrate(source,done,game=game)
   return True
 return False
def read_calibration(path=calfile):
 try:
  data=json.loads(path.read_text('utf8'))
  return {k:v for k,v in data.items() if isinstance(v,list) and len(v)==4 and all(isinstance(x,(int,float)) for x in v) and 0<=v[0]<v[2]<=1 and 0<=v[1]<v[3]<=1}
 except (ValueError,OSError,AttributeError):return {}
calibrations=read_calibration()
if not calfile.exists() and not test:
 prior=read_calibration(rootdir/'calibration.json')
 for task in tasks:
  for source in task['sources']:
   if source in prior:calibrations[calkey(gameof(task),source)]=prior[source]
 if calibrations:
  try:
   tmp=calfile.with_suffix('.tmp')
   tmp.write_text(json.dumps(calibrations,ensure_ascii=False),'utf8');os.replace(tmp,calfile)
  except OSError:pass

def calibrated(image,source,generation,game=legacy,locked=None):
 bounds=locked if locked is not None else calibrations.get(calkey(game,source))
 if 'Let’' in game:generation=8
 if not bounds:return image
 h,w=image.shape[:2]
 l,t,r,b=[round(n*m) for n,m in zip(bounds,(w,h,w,h))]
 if r-l<8 or b-t<8:return image
 # User-selected area is the entire game screen. Avoid a second automatic crop.
 ratio={1:160/144,2:160/144,3:1.5,4:4/3,5:4/3,6:5/3,7:5/3}.get(generation,16/9)
 return cv2.resize(image[t:b,l:r],(360,round(360/ratio)),interpolation=cv2.INTER_AREA)

def suggest_bounds(image,game):
 h,w=image.shape[:2]
 gen=int(game[0])
 if gen in (4,5,6,7) and 'Let’' not in game:
  ratio=4/3 if gen in (4,5) else 5/3
  if w/h<1.12:return [0,0,w,round(w/ratio)]
  if w/h>2.35:return [0,0,round(h*ratio),h]
  if gen in (4,5) and abs(w/h-ratio)<.015:return [0,0,w,h]
 if gen in (1,2) and w/h<=1.28:return [0,0,w,h]
 mask=image.max(axis=2)>24
 ys=np.flatnonzero(mask.mean(axis=1)>.06)
 xs=np.flatnonzero(mask.mean(axis=0)>.06)
 if len(xs)<w*.35 or len(ys)<h*.32:return [0,0,w,h]
 return [int(xs[0]),int(ys[0]),int(xs[-1])+1,int(ys[-1])+1]

def calibrate(source,done,preview=None,game=legacy):
 key=calkey(game,source)
 if not source:return notice(tr('校准画面'),tr('请先选择采集来源。'))
 if any(gameof(t)==game and source in t['sources'] and (t['running'] or t['id'] in pending) for t in tasks):
  return notice(tr('来源正在使用'),tr('请先暂停使用此来源的任务，再调整识别区域。'))
 pane=page(tr('校准画面'))
 ttk.Label(pane,text=tr(game)+'    /    '+source,foreground=dim,wraplength=570).pack()
 ttk.Label(pane,text=tr('请检查黄框是否完整覆盖游戏画面。若有偏差，请拖动边角调整，避开黑边和下屏。'),wraplength=570).pack(pady=4)
 images=ttk.Frame(pane);images.pack(pady=6)
 left=ttk.Frame(images);left.pack(side=LEFT,padx=4)
 right=ttk.Frame(images);right.pack(side=LEFT,padx=4)
 ttk.Label(left,text=tr('采集画面 · 拖动调整')).pack()
 ttk.Label(right,text=tr('识别预览')).pack()
 view=Canvas(left,width=356,height=236,bg='#151923',highlightthickness=0,cursor='crosshair')
 view.pack()
 result=Canvas(right,width=208,height=236,bg='#151923',highlightthickness=0)
 result.pack()
 statusline=StringVar(value=tr('读取画面中…'))
 ttk.Label(pane,textvariable=statusline).pack()
 tools=row(pane)
 statebox={}
 def draw(bounds):
  l,t,r,b=bounds
  statebox['bounds']=bounds
  w,h=statebox['size']
  x,y,s=statebox['geometry']
  view.delete('guide')
  x1,y1,x2,y2=x+l*s,y+t*s,x+r*s,y+b*s
  for rect in [(x,y,x+w*s,y1),(x,y2,x+w*s,y+h*s),(x,y1,x1,y2),(x2,y1,x+w*s,y2)]:
   view.create_rectangle(*rect,outline='',fill='black',stipple='gray50',tags='guide')
  view.create_rectangle(x1,y1,x2,y2,outline='#ffce54',width=2,tags='guide')
  for xx in (x1,x2):
   for yy in (y1,y2):view.create_rectangle(xx-4,yy-4,xx+4,yy+4,fill='#ffce54',outline='#252525',tags='guide')
  piece=statebox['raw'][t:b,l:r]
  if piece.size:
   scale=min(204/(r-l),232/(b-t))
   shown=cv2.resize(piece,(max(1,round((r-l)*scale)),max(1,round((b-t)*scale))))
   result.photo=PhotoImage(data=base64.b64encode(cv2.imencode('.png',shown)[1]))
   result.delete('all');result.create_image(104,118,image=result.photo)
  statusline.set((f'Crop {r-l} × {b-t}  L {l}  T {t}  R {w-r}  B {h-b}   Drag edges to adjust or drag inside to redraw.' if english else f'识别区 {r-l} × {b-t}    左 {l}   上 {t}   右 {w-r}   下 {h-b}    拖动边缘微调，框内拖动重画'))
 def received(im):
  if not pane.winfo_exists():return
  if im is None or im.max()<28:
   statusline.set(tr('没有读到有效画面，请切换到游戏后刷新。'));return
  h,w=im.shape[:2];s=min(342/w,222/h)
  x,y=(356-w*s)/2,(236-h*s)/2
  statebox.update(size=(w,h),geometry=(x,y,s),raw=im,auto=suggest_bounds(im,game))
  shown=cv2.resize(im,(round(w*s),round(h*s)))
  view.photo=PhotoImage(data=base64.b64encode(cv2.imencode('.png',shown)[1]))
  view.delete('all');view.create_image(x,y,image=view.photo,anchor=NW)
  draw([round(n*m) for n,m in zip(calibrations[key],(w,h,w,h))] if key in calibrations else statebox['auto'])
 def pointer(ev):
  x,y,s=statebox['geometry'];w,h=statebox['size']
  return max(0,min(w,round((ev.x-x)/s))),max(0,min(h,round((ev.y-y)/s)))
 def start(ev):
  if 'bounds' not in statebox:return
  x,y=pointer(ev);l,t,r,b=statebox['bounds'];gap=9/statebox['geometry'][2]
  horizontal=0 if abs(x-l)<gap else 2 if abs(x-r)<gap else None
  vertical=1 if abs(y-t)<gap else 3 if abs(y-b)<gap else None
  statebox['drag']=(x,y,horizontal,vertical)
 def drag(ev):
  if 'drag' not in statebox:return
  u,v,i,j=statebox['drag'];x,y=pointer(ev)
  coords=statebox['bounds'][:]
  if i is None and j is None:coords=[min(x,u),min(y,v),max(x,u),max(y,v)]
  if i is not None:coords[i]=x
  if j is not None:coords[j]=y
  if coords[2]-coords[0]>=16 and coords[3]-coords[1]>=16:draw(coords)
 view.bind('<Button-1>',start);view.bind('<B1-Motion>',drag)
 def fetch():
  statebox.clear();view.delete('all');result.delete('all');statusline.set(tr('读取画面中…'))
  if preview is not None:received(preview)
  else:jobs.put(('sample',(source,received)))
 def store():
  if 'bounds' not in statebox:return
  w,h=statebox['size']
  updated=dict(calibrations);updated[key]=[n/m for n,m in zip(statebox['bounds'],(w,h,w,h))]
  try:
   tmp=calfile.with_suffix('.tmp');tmp.write_text(json.dumps(updated,ensure_ascii=False),'utf8');os.replace(tmp,calfile)
  except OSError as ex:return notice(tr('保存失败'),str(ex))
  calibrations[key]=updated[key]
  back();done()
 def detect():
  if preview is not None:received(preview)
  else:
   statebox.clear();view.delete('all');result.delete('all');statusline.set(tr('重新检测中…'))
   def refreshed(im):
    received(im)
    if pane.winfo_exists() and 'auto' in statebox:draw(statebox['auto'])
   jobs.put(('sample',(source,refreshed)))
 btn(tools,tr('重新检测'),detect)
 btn(tools,tr('完整画面'),lambda:'size' in statebox and draw([0,0,*statebox['size']]))
 btn(tools,tr('恢复默认'),lambda:'auto' in statebox and draw(statebox['auto']))
 btn(pane.footer,tr('确认并保存'),store,True,RIGHT)
 fetch()

def source_button(parent,var,game):
 def update(*a):
  ok=calkey(game.get(),var.get()) in calibrations
  tag='Saved.TButton' if ok else 'Pending.TButton'
  button.configure(text=tr('● 已校准') if ok else tr('● 待校准'),style=tag)
  style.configure(tag,foreground=('#157450' if light else '#95edb8') if ok else ('#925400' if light else '#ffce54'))
 button=btn(parent,tr('待校准'),lambda:calibrate(var.get(),update,game=game.get()))
 var.trace_add('write',update);game.trace_add('write',update);update()
 def selected(event):missing(game.get(),[var.get()],update)
 return selected

def sample_region(form,source,generation,save_region,preview=None,game=legacy):
 if not source:return notice(tr('采集特征'),tr('请先选择第一路采集来源。'))
 panel=page(tr('自选特征'))
 hint=ttk.Label(row(panel),text=tr('正在读取第一路画面…'),wraplength=540);hint.pack(anchor=W)
 def received(image):
  if not panel.winfo_exists():return
  if image is None:
   hint.configure(text=tr('读取失败，请检查 OBS 采集来源。'));return
  img=screen(calibrated(image,source,generation,game),generation)
  hint.configure(text=tr('拖框选择每轮只出现一次的固定图标或文字，避开精灵和变化的数字。'))
  view=Canvas(panel,width=576,height=324,bg=card,highlightthickness=0,cursor='crosshair')
  view.pack()
  view.photo=PhotoImage(data=base64.b64encode(cv2.imencode('.png',cv2.resize(img,(576,324)))[1]))
  view.create_image(0,0,image=view.photo,anchor=NW)
  rect=view.create_rectangle(0,0,0,0,width=2,outline='#ff7636')
  def begin(a):view.coords(rect,a.x,a.y,a.x,a.y)
  def drag(a):
   x,y,*_=view.coords(rect);view.coords(rect,x,y,max(0,min(576,a.x)),max(0,min(324,a.y)))
  view.bind('<Button-1>',begin);view.bind('<B1-Motion>',drag)
  def accept():
   x,y,r,b=[round(v/1.8) for v in view.coords(rect)]
   x,r=sorted((x,r));y,b=sorted((y,b))
   region=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)[y:b,x:r]
   if r-x<12 or b-y<6 or region.std()<12:return notice(tr('特征过小'),tr('请框选更大、明暗变化更明显的区域。'))
   save_region([x,y,r-x,b-y,region.tobytes().hex()]);back()
  btn(panel.footer,tr('使用框选区域'),accept,True)
 if preview is not None:received(preview)
 else:jobs.put(('sample',(source,received)))

def sample_name(source,game,method,save_name):
 panel=page(tr('框选敌方名字'))
 hint=ttk.Label(row(panel),text=tr('正在读取第一路画面…'),wraplength=550);hint.pack(anchor=W)
 def received(image):
  if not panel.winfo_exists():return
  if image is None:
   hint.configure(text=tr('读取失败，请返回检查第一路 OBS 来源后重试。'));return
  img=calibrated(image,source,int(game[0]),game)
  frame=wild_frame(img,game,method)
  height,width=frame.shape[:2]
  view=Canvas(panel,highlightthickness=0,cursor='crosshair')
  view.pack()
  action=btn(panel.footer,'',None,True)
  def show(left=0,top=0,right=width,bottom=height,precise=False):
   hint.configure(text=tr('只框选敌方完整名字，不含性别符号和等级。可重新拖框。') if precise else
                  tr('先拖框圈住敌方名字及周围少量空白，放大后再精确框选。'))
   w,h=right-left,bottom-top
   scale=min(600/w,240/h,10 if precise else 1.5)
   vw,vh=round(w*scale),round(h*scale)
   large=cv2.resize(frame[top:bottom,left:right],(vw,vh),interpolation=cv2.INTER_NEAREST)
   view.configure(width=vw,height=vh);view.delete('all')
   view.photo=PhotoImage(data=base64.b64encode(cv2.imencode('.png',large)[1]))
   view.create_image(0,0,image=view.photo,anchor=NW)
   rect=view.create_rectangle(0,0,0,0,width=2,outline='#ff7636')
   start=[0,0]
   def begin(a):
    start[:]=[a.x,a.y];view.coords(rect,*start,*start)
   def drag(a):view.coords(rect,*start,max(0,min(vw,a.x)),max(0,min(vh,a.y)))
   view.bind('<Button-1>',begin);view.bind('<B1-Motion>',drag)
   def accept():
    x,y,r,b=view.coords(rect)
    x,r=sorted(left+round(v*w/vw) for v in (x,r))
    y,b=sorted(top+round(v*h/vh) for v in (y,b))
    if not precise:
     if r-x<4 or b-y<3:return notice(tr('请重新框选'),tr('请拖框圈住完整名字。'))
     return show(max(0,x-5),max(0,y-4),min(width,r+5),min(height,b+4),True)
    try:target=sample_wild_target(img,game,method,x,y,r-x,b-y)
    except ValueError as exc:return notice(tr('请重新框选'),tr(str(exc))+tr('。请检查校准，避开空白、性别和等级。'))
    save_name(target);back()
   action.configure(text=tr('使用这个名字') if precise else tr('放大选区'),command=accept)
  if method==WILD:show(14,15,74,36,True)
  else:
   btn(panel.footer,tr('返回全图'),show)
   show()
 jobs.put(('sample',(source,received)))

def edit(t=None):
 if t and (t['running'] or t['ended'] or t['id'] in pending):return
 if not connected:return config()
 w=page(tr('编辑任务') if t else tr('新建任务'))
 name=StringVar(value=t['name'] if t else '');num=IntVar(value=len(t['sources']) if t else 1)
 catalog=edit_games(t)
 game=StringVar(value=t.get('game',legacy) if t else legacy)
 method=StringVar(value=edit_method(t) if t else next(iter(catalog[game.get()])))
 f=row(w);ttk.Label(f,text=tr('游戏版本  ')).pack(side=LEFT)
 games=ttk.Combobox(f,values=list(map(tr,catalog)),width=46 if english else 37,state='readonly');games.pack(side=LEFT)
 f=row(w);ttk.Label(f,text=tr('刷闪方式  ')).pack(side=LEFT)
 methods=ttk.Combobox(f,values=list(map(tr,catalog[game.get()])),width=46 if english else 37,state='readonly');methods.pack(side=LEFT)
 games.set(tr(game.get()));methods.set(tr(method.get()))
 reference=[t.get('reference') if t else None]
 feedback=ttk.Label(row(w),foreground=dim,wraplength=540);feedback.pack(anchor=W)
 scope=ttk.Frame(feedback.master)
 only=BooleanVar(value=bool(t and targeted(t)))
 target=[t.get('wildTarget') if only.get() else None]
 context=(game.get(),method.get())
 ttk.Label(scope,text=tr('计数范围  ')).pack(side=LEFT)
 for title,value in [(tr('全部野生精灵'),False),(tr('仅指定精灵'),True)]:
  ttk.Radiobutton(scope,text=title,value=value,variable=only,command=lambda:describe()).pack(side=LEFT,padx=3)
 def remember_name(data):
  target[0]=data;describe()
 def capture_name():
  source=lines[0][1].get()
  if source not in sources or not source:return notice(tr('采集名字'),tr('请先选择第一路采集来源。'))
  if not missing(game.get(),[source],capture_name):sample_name(source,game.get(),method.get(),remember_name)
 take=btn(scope,tr('采集名字'),capture_name)
 preview=ttk.Label(scope)
 def describe(*args):
  nonlocal context
  if context!=(game.get(),method.get()):
   context=(game.get(),method.get())
   target[0]=None;only.set(False)
  key=catalog[game.get()][method.get()]
  info={'starter':tr('御三家选择界面按轮计数，切换三只不应加三次'),'sw':tr('等待对战操作菜单与敌方血条。训练家战也可能计入。'),'legacy':tr('第三世代 · 红宝石、蓝宝石、绿宝石、火红、叶绿'),'custom':tr('已保存区域') if reference[0] else tr('选好来源后，点击下方「采集特征」'),'horde':tr('五个敌方血条出现后计 1 轮，总数加 5'),'sos':tr('检测双血条重新出现。使用招式后界面恢复可能误计。'),'pla':tr('仅统计战斗，不统计地图刷新、群体数量或直接投球'),'adventure':tr('粉色选择带走宝可梦页面出现时计 1 轮'),'egg4':tr('检测孵化背景和底部消息框'),'sm':tr('根据对话框推测进战，战斗内消息可能重复'),'lg':tr('根据捕捉菜单判断，不统计连锁成功次数')}
  info['gb']=tr('VC · 从战斗外开始，检测野生宝可梦登场和队伍图标，仅计轮。')
  info['stats1']=info['stats2']=tr('VC · 领取后打开能力信息第一页，停留约 1 秒。每轮只检查一次。')
  info['egg2']=tr('VC · 在孵蛋前开始，破壳后的结果画面请停留约 1 秒。')
  info['bd']=tr('从战斗外开始，操作菜单出现计 1 轮。训练家战也可能计入。')
  info['bd_start']=tr('在打开公文包前开始。选中御三家后，在确认画面停留约 1 秒，首战操作菜单出现计 1 轮。')
  info['statsBD']=tr('领取后打开宝可梦信息第一页，停留约 1 秒。每轮只检查一次。')
  info['eggBD']=tr('在孵蛋前开始，破壳后的结果画面请停留约 1 秒。')
  info['raid']=tr('请在进入红白组队界面前启动。首领登场计 1 场，胜负均计，取消组队不计。')
  info['egg8']=tr('在孵蛋动画开始前启动。破壳后进入金色画面时计 1 只，无需停留在结果对话框。')
  info['bw_grass']=tr('每场计 1 轮，双打额外加 1 只。总轮数包含双打轮数。')
  for box in double_boxes:
   if key=='bw_grass':box.pack(side=LEFT)
   else:box.pack_forget()
  feedback.configure(text=info.get(key,tr('实验规则，仅计进入战斗的轮数。请从战斗外开始。')))
  if supports_wild_target(*context):
   if key=='legacy':feedback.pack_forget()
   else:feedback.pack(anchor=W)
   scope.pack(anchor=W)
   take.pack_forget();preview.pack_forget()
   if only.get():
    ready=valid_encounter_target(*context,target[0])
    take.configure(text=tr('重新采集') if ready else tr('采集名字'));take.pack(side=LEFT,padx=4)
    if ready:
     x,y,width,height,data=target[0]
     gray=np.frombuffer(bytes.fromhex(data),np.uint8).reshape(height,width)
     scale=min(2,135/width,32/height)
     thumb=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
     preview.photo=PhotoImage(data=base64.b64encode(cv2.imencode('.png',thumb)[1]))
     preview.configure(image=preview.photo);preview.pack(side=LEFT)
  else:
   scope.pack_forget();feedback.pack(anchor=W)
  if key=='custom':sample.pack(side=LEFT,padx=4)
  else:sample.pack_forget()
 def game_changed(*a):
  reference[0]=None
  game.set(list(catalog)[games.current()])
  methods.configure(values=list(map(tr,catalog[game.get()])));methods.current(0);method_changed()
 def method_changed(*a):
  method.set(list(catalog[game.get()])[methods.current()]);describe()
 games.bind('<<ComboboxSelected>>',game_changed);methods.bind('<<ComboboxSelected>>',method_changed)
 f=row(w);ttk.Label(f,text=tr('任务名  ')).pack(side=LEFT);ttk.Entry(f,textvariable=name,width=25).pack(side=LEFT)

 ident=sprite(t) if t else '0'
 avatar=StringVar(value=tr('蛋') if ident=='egg' else options[int(ident)+1] if int(ident) else options[0])
 f=row(w);ttk.Label(f,text=tr('闪光头像  ')).pack(side=LEFT)
 def pick():
  pop=page(tr('选择闪光头像'))
  query=StringVar()
  ttk.Label(row(pop),text=tr('输入中文名或图鉴编号')).pack(anchor=W)
  search=ttk.Entry(row(pop),textvariable=query,width=30);search.pack(fill=X);search.focus_set()
  area=row(pop)
  style.configure('Picker.Treeview',rowheight=50)
  listing=ttk.Treeview(area,show='tree',height=7,style='Picker.Treeview',selectmode='browse')
  rail=ttk.Scrollbar(area,command=listing.yview);rail.pack(side=RIGHT,fill=Y)
  listing.configure(yscrollcommand=rail.set);listing.column('#0',width=275)
  listing.pack(side=LEFT)
  thumbs={}
  def visible(first,last):
   rail.set(first,last)
   rows=listing.get_children()
   start=max(0,int(float(first)*len(rows))-1)
   for key in rows[start:start+12]:
    i=int(key)
    if i not in thumbs:
     img=ball if i==0 else pics['egg'] if i==1 else PhotoImage(file=str(assets/f'{i-1}.png'))
     thumbs[i]=img.subsample(3 if i==1 else 2)
    if not listing.item(key,'image'):listing.item(key,image=thumbs[i])
  listing.configure(yscrollcommand=visible)
  def populate(*a):
   listing.delete(*listing.get_children())
   for i,title in enumerate(options):
    if query.get().strip().casefold() in title.casefold():listing.insert('',END,str(i),text='   '+title)
   if listing.get_children():
    listing.selection_set(listing.get_children()[0]);listing.yview_moveto(0);visible(0,1)
  def dismiss():
   back()
  def accept(*a):
   if listing.selection():
    avatar.set(options[int(listing.selection()[0])]);picker.configure(text=avatar.get()+'   ▾');dismiss()
  query.trace_add('write',populate);populate()
  listing.bind('<Double-1>',accept);listing.bind('<Return>',accept);search.bind('<Return>',accept)
  btn(pop.footer,tr('使用选中头像'),accept,True)
 picker=btn(f,avatar.get()+'   ▾',pick)

 f=row(w);ttk.Label(f,text=tr('屏幕数量  ')).pack(side=LEFT);box=ttk.Combobox(f,textvariable=num,values=list(range(1,7)),state='disabled' if t else 'readonly',width=4);box.pack(side=LEFT)
 ttk.Label(row(w),text=tr('自动校准可能有误差，请检查预览框。若未框准游戏画面，请点击「校准」手动调整。'),foreground=dim,wraplength=540,justify=LEFT).pack(anchor=W)
 lines=[];double_boxes=[];double_values=[]
 for i in range(6):
  f=ttk.Frame(w);s=StringVar(value=t['sources'][i] if t and i<num.get() else '');n=StringVar(value=str(t['counts'][i]) if t and i<num.get() else '0')
  ttk.Label(f,text=(f'Screen {i+1}  ' if english else f'第 {i+1} 路  ')).pack(side=LEFT);source_box=ttk.Combobox(f,textvariable=s,values=sources,state='readonly',width=13 if english else 17);source_box.pack(side=LEFT);ttk.Label(f,text=tr('  轮数 ')).pack(side=LEFT);ttk.Entry(f,textvariable=n,width=8).pack(side=LEFT);lines.append((f,s,n))
  extra=StringVar(value=str(t['doubles'][i]) if t and t.get('rule')=='bw_grass' and i<num.get() else '0')
  df=ttk.Frame(f);double_boxes.append(df);double_values.append(extra)
  ttk.Label(df,text=tr('  其中双打 ')).pack(side=LEFT);ttk.Entry(df,textvariable=extra,width=6).pack(side=LEFT)
  source_box.bind('<<ComboboxSelected>>',source_button(f,s,game))
 footer=w.footer
 def remember(region):reference[0]=region;describe()
 def capture_feature():
  source=lines[0][1].get()
  if not missing(game.get(),[source],capture_feature):sample_region(w,source,int(game.get()[0]),remember,game=game.get())
 sample=btn(footer,tr('采集特征'),capture_feature)
 describe()
 def show(*a):
  for i,(f,s,n) in enumerate(lines):
   f.pack_forget()
   if i<num.get():f.pack(padx=14,pady=4)
 box.bind('<<ComboboxSelected>>',show);show()
 def submit():
  ss=[s.get() for f,s,n in lines[:num.get()]];ns=[n.get() for f,s,n in lines[:num.get()]]
  if not name.get().strip() or len(set(ss))!=len(ss) or any(s not in sources for s in ss) or not all(n.isdecimal() for n in ns):return notice(tr('无法保存'),tr('请填写名称、选择本任务内不重复的采集来源，并输入非负整数。'),parent=w)
  if missing(game.get(),ss,lambda:submit()):return
  rule=catalog[game.get()][method.get()]
  selected=supports_wild_target(game.get(),method.get()) and only.get()
  if selected and (context!=(game.get(),method.get()) or not valid_encounter_target(*context,target[0])):
   return notice(tr('缺少名字'),tr('请在目标精灵出战时点击「采集名字」，框选完整的敌方名字。'))
  if rule=='custom' and not reference[0]:return notice(tr('缺少特征'),tr('请先采集特征。'))
  if rule=='bw_grass':
   ds=[v.get().strip() for v in double_values[:num.get()]]
   if any(not v.isdecimal() or len(v)>15 or int(v)>int(n) for n,v in zip(ns,ds)):
    return notice(tr('双打轮数有误'),tr('每一路的双打轮数必须在 0 和总轮数之间。'))
  u=t if t else dict(id=uuid.uuid4().hex,generation=3,method='宝石野外遇敌',running=False,ended=False)
  u['sprite']='egg' if avatar.get()==tr('蛋') else str(int(avatar.get()[:3]))
  if selected:u.update(wildOnly=True,wildTarget=target[0])
  else:
   u.pop('wildOnly',None);u.pop('wildTarget',None)
  if rule=='bw_grass':u['doubles']=list(map(int,ds))
  else:u.pop('doubles',None)
  u.update(game=game.get(),generation=int(game.get()[0]),rule=rule,reference=reference[0] if rule=='custom' else None)
  u.update(name=name.get().strip(),sources=ss,counts=list(map(int,ns)),method=method.get())
  if not t:tasks.append(u)
  save();back();choose(u);expanded.add(u['id']);switch();cv.yview_moveto(0)
  if t:jobs.put(('publish',u))
 btn(footer,tr('保存任务'),submit,True)
def end():
 t=current()
 if not t or t['ended'] or t['running'] or t['id'] in pending:return
 def finish():
  t['ended']=True;save();refresh()
 notice(tr('结束统计'),tr('将「')+t['name']+tr('」移入历史记录？'),finish)
def export():
 form=page(tr('导出记录'))
 folder=rootdir/('Exports' if english else '导出记录')
 path=StringVar(value=str(folder/(tr('刷闪记录-')+time.strftime('%Y%m%d-%H%M%S')+'.json')))
 ttk.Label(row(form),text=tr('保存位置（可直接粘贴文件夹路径或完整 JSON 文件名）')).pack(anchor=W)
 field=ttk.Entry(row(form),textvariable=path);field.pack(fill=X);field.xview_moveto(1)
 def write():
  try:
   dest=Path(path.get().strip().strip('"'))
   if not dest.is_absolute():return notice(tr('导出记录'),tr('请输入完整路径。'))
   if dest.is_dir():dest=dest/(tr('刷闪记录-')+time.strftime('%Y%m%d-%H%M%S')+'.json')
   if dest.suffix.lower()!='.json':return notice(tr('导出记录'),tr('文件名需要以 .json 结尾。'))
   if dest.parent==folder:folder.mkdir(exist_ok=True)
   with dest.open('x',encoding='utf8') as out:json.dump(tasks,out,ensure_ascii=False,indent=2)
  except FileExistsError:return notice(tr('导出记录'),tr('文件已存在，请更换文件名。'))
  except (OSError,ValueError) as ex:return notice(tr('导出失败'),str(ex))
  back();notice(tr('导出成功'),str(dest))
 btn(form.footer,tr('保存记录'),write,True)

def batch(on):
 if not connected:return config()
 if on:
  owners={}
  for t in tasks:
   if t['ended']:continue
   if not t['running'] and not check_target(t):return
   for s in t['sources']:
    if s in owners:return notice(tr('无法全部开始'),(f"“{owners[s]}” and “{t['name']}” share {s}. Start one hunt at a time." if english else f"「{owners[s]}」和「{t['name']}」共用 {s}，请单独启动需要的任务。"))
    owners[s]=t['name']
  for t in tasks:
   if not t['ended'] and not t['running'] and missing(gameof(t),t['sources'],lambda:batch(True)):return
 for t in tasks:
  if not t['ended'] and t['running']!=on:toggle(t)

live=btn(nav,tr('▣  当前任务'),switch);past=btn(nav,tr('◷  历史记录'),lambda:switch(True))
action=btn(nav,tr('＋ 新建任务'),edit,True,RIGHT)
btn(bottom,tr('▶  全部开始'),lambda:batch(True),True);btn(bottom,tr('Ⅱ  全部暂停'),lambda:batch(False))
btn(bottom,tr('导出记录'),export,side=RIGHT)
hint=ttk.Label(bottom,text=tr('  F6 开始 / 暂停   F7 −1   F8 +1'),foreground=dim);hint.pack(side=LEFT)
app.bind('<MouseWheel>',wheel)
# Scrolling a long task form must not silently change a source.
def wheel_over_choice(event):
 wheel(event)
 return 'break'
app.bind_class('TCombobox','<MouseWheel>',wheel_over_choice)
def pump():
 global connected,sources,retry_id
 while not events.empty():
  op,v=events.get()
  if op=='connected':connected=True;sources=v;state.set(tr('已连接 OBS  ·  ')+str(len(v))+(' source' if english and len(v)==1 else tr(' 路来源')))
  elif op=='offline':
   connected=False;pending.clear()
   was_active=any(t['running'] for t in tasks)
   for t in tasks:t['running']=False
   if was_active:save()
   state.set(tr('等待 OBS · 自动重连'))
   if credentials and retry_id is None:retry_id=app.after(4000,retry_obs)
  elif op=='text_unavailable':
   task,reason=v
   pending.discard(task['id']);task['running']=False
   save();refresh();notice(tr('无法显示计数'),(f"“{task['name']}” paused. {tr(reason)}" if english else f"「{task['name']}」已暂停。{reason}"))
  elif op=='error':
   connected=False;pending.clear();state.set(tr('已断开 · 请重新连接'))
   for t in tasks:t['running']=False
   save();refresh();notice(tr('已暂停统计'),tr(v))
  elif op=='sample':v[0](v[1]);continue
  elif op=='mapped':save();continue
  elif op=='hit':
   task,lane_index,size=v
   change(task,lane_index,1,size-1)
   if not test:
    try:
     with (rootdir/'自动计数.tsv').open('a',encoding='utf-8-sig') as log:
      print(time.strftime('%Y-%m-%d %H:%M:%S'),task['id'][:8],task.get('rule','legacy'),lane_index+1,task['counts'][lane_index],total_count(task),sep='\t',file=log)
    except OSError:pass
   continue
  else:v['running']=op=='started';pending.discard(v['id']);save()
  refresh()
 app.after(50,pump)

app.bind('<F6>',lambda a:not pages and toggle(current()));app.bind('<F7>',lambda a:not pages and adjust(-1));app.bind('<F8>',lambda a:not pages and adjust(1))
def close():
 for t in tasks:t['running']=False
 save();app.destroy()
app.protocol('WM_DELETE_WINDOW',close)
switch()
if test and not english:
 def failure(kind,value,tb):
  lines=[]
  while tb:
   lines.append(str(tb.tb_lineno));tb=tb.tb_next
  (rootdir/'failure').write_text(repr(value)+str(lines),'utf8');app.quit()
 app.report_callback_exception=failure
 msg.showerror=lambda *a:failure(None,a,None)
 (rootdir/'failure').write_text('','utf8')
 class Mock:
  text_kinds=['window_capture','text_gdiplus_v3','text_ft2_source_v2']
  def call(self,kind,**kw):
   if kind=='GetInputKindList':
    assert kw=={'unversioned':False}
    return {'inputKinds':self.text_kinds}
   if kind=='CreateInput':assert kw['inputKind']=='text_gdiplus_v3'
   if kind=='GetInputList':return {'inputs':[dict(inputName='测试',inputKind='window_capture'),dict(inputName='Switch',inputKind='dshow_input'),dict(inputName='麦克风',inputKind='wasapi_input_capture'),dict(inputName='ShinyCounter test1234',inputKind='text_gdiplus_v2')]}
   if kind=='GetCurrentProgramScene':return {'currentProgramSceneName':'mock'}
   if kind=='CreateInput' and kw['inputName']=='草丛测试':
    self.grass_text=kw['inputSettings']['text']
    return {}
   if kind=='CreateInput':
    assert kw['inputSettings']=={'text':'73' if kw['inputName']=='旧任务测试' else '23'}
   if kind=='GetSceneList':return {'scenes':[]}
   if kind=='SetInputName':assert kw['newInputName']=='测试 (2)'
   if kind=='SetInputSettings':assert kw['inputSettings']=={'text':'22'}
   if kind=='GetSourceScreenshot':return {'imageData':'data:,'+base64.b64encode(e.cv2.imencode('.png',e.np.zeros((160,240,3),e.np.uint8))[1]).decode()}
   return {}
 probe=Mock()
 for kinds,expected_kind in [
  (['text_gdiplus_v2','text_ft2_source_v2'],'text_gdiplus_v2'),
  (['text_gdiplus_v10','text_gdiplus_v3','text_gdiplus'],'text_gdiplus_v10'),
  (['text_ft2_source_v2','text_gdiplus_extra'],'text_ft2_source_v2'),
  (['text_ft2_source'],'text_ft2_source'),
  (['text_gdiplus'],'text_gdiplus')]:
  probe.text_kinds=kinds
  assert e.text_input_kind(probe)==expected_kind
 probe.text_kinds=['window_capture','text_gdiplus_v2_filter']
 try:e.text_input_kind(probe)
 except e.TextSourceUnavailable:pass
 else:raise AssertionError('unavailable text source')
 e.obs=Mock();connected=True;tasks[:]=[dict(id='test1234',name='测试',sources=['gba1'],counts=[22],running=False,ended=False)]
 assert capture_sources(e.obs)==["测试","Switch"]
 for i in names:PhotoImage(file=str(assets/(i+'.png')))
 tasks[0]['sprite']='380';expanded.add('test1234')
 refresh();app.update_idletasks()
 for icon in ('egg','0','380'):
  tasks[0]['sprite']=icon;flip();app.update_idletasks()
  assert scene.img.get(0,0)==tuple(bytes.fromhex(bg[1:]))
  for key,img in skins.items():
   assert not img.transparency_get(0,0)
   assert img.get(0,0)==tuple(bytes.fromhex((card if key.startswith('Card.') else bg)[1:]))
   # A single fill reaches every edge, including the bottom on hover.
   center=img.get(11,11)
   assert all(img.get(x,y)==center for x,y in ((0,11),(21,11),(11,0),(11,19),(11,20),(11,21)))
  for tag in ('Go.TButton','TButton','Card.Go.TButton','Card.TButton'):
   assert skins[tag].get(11,11)!=skins[tag+'hot'].get(11,11)
  live.state(['active']);app.update_idletasks()
  assert style.lookup('Go.TButton','background',('active',))==bg
  live.state(['!active'])
 flip();app.update_idletasks()
 assert mode.winfo_ismapped() and mode.winfo_width()>35 and scroll.winfo_width()>2
 assert scene.img.width()==scene.winfo_width()
 calibrations[calkey(legacy,'gba1')]=[0,0,1,1]
 toggle(tasks[0]);assert pending
 def check():
  assert tasks[0]['running'] and '暂停' in widgets['test1234'][1].cget('text') and tasks[0]['obsName']=='测试 (2)'
  adjust(1);toggle(tasks[0]);app.after(400,done)
 def done():
  assert not tasks[0]['running'] and tasks[0]['counts']==[23]
  def descendants(parent):
   for child in parent.winfo_children():
    yield child
    yield from descendants(child)
  def click(text):
   app.update_idletasks()
   assert not any(isinstance(c,Toplevel) for c in app.winfo_children())
   next(c for c in descendants(pages[-1]) if isinstance(c,ttk.Button) and text in c.cget('text')).invoke()
  app.attributes('-topmost',True);app.geometry('760x510')
  global credentials
  credentials=(4466,'test-secret')
  config();app.update_idletasks()
  panel=pages[-1]
  assert abs(2*panel.winfo_x()+panel.winfo_width()-app.winfo_width())<3
  assert abs(2*panel.winfo_y()+panel.winfo_height()-app.winfo_height())<3
  assert panel.grab_current()==panel
  assert [c.get() for c in descendants(panel) if type(c)==ttk.Entry]==['4466','test-secret']
  click('返回');credentials=None
  change(tasks[0],0,None);click('返回')
  menu(tasks[0],None);click('编辑任务和头像');click('返回')
  end();click('确认');assert v.exists('test1234') and not widgets
  switch(True);v.selection_set('test1234');remove();click('确认');assert not tasks
  export();click('返回')
  edit()
  form=pages[-1].form
  games_box,methods_box=[c for c in descendants(form) if isinstance(c,ttk.Combobox)][:2]
  app.update_idletasks();assert games_box.get()==legacy and games_box.winfo_ismapped()
  assert methods_box.get()=='宝石野外遇敌'
  radios=[c for c in descendants(form) if isinstance(c,ttk.Radiobutton)]
  assert radios[0].instate(['selected'])
  radios[1].invoke();app.update_idletasks()
  assert any(isinstance(c,ttk.Button) and c.cget('text')=='采集名字' and c.winfo_ismapped() for c in descendants(form))
  radios[0].invoke()
  assert not targeted(dict(method=WILD))
  assert targeted(dict(method=WILD,wildOnly=True)) and not valid_wild_target(None)
  assert not targeted(dict(method=HATCH,wildOnly=True))
  assert sum(supports_wild_target(g,m) for g in GAMES for m in GAMES[g])==13
  assert not supports_wild_target('4 · 钻石／珍珠／白金','宝可追踪（进战）')
  assert targeted(dict(game=VC1,method=VC_WILD,wildOnly=True))
  expected=['宝石野外遇敌','宝石孵蛋','宝石定点领取刷闪','火红叶绿野外遇敌','火红叶绿定点领取刷闪']
  assert list(methods_box.cget('values'))==expected+[CUSTOM]
  for method_name in expected:
   methods_box.set(method_name);methods_box.event_generate('<<ComboboxSelected>>')
   assert GAMES[legacy][methods_box.get()]=='legacy'
   assert not GBA_DETECTORS[methods_box.get()]().feed(np.zeros((160,240,3),np.uint8))
  games_box.set('4 · 心金／魂银');games_box.event_generate('<<ComboboxSelected>>')
  assert methods_box.get()==next(iter(GAMES['4 · 心金／魂银']))
  field=next(c for c in descendants(form) if type(c)==ttk.Entry)
  field.insert(0,'测试保留')
  box=next(c for c in descendants(form) if isinstance(c,ttk.Combobox) and len(c.cget('values'))==6)
  box.current(5);box.event_generate('<<ComboboxSelected>>');app.update_idletasks()
  assert len([c for c in descendants(form) if type(c)==ttk.Entry and c.winfo_ismapped()])==7
  assert form.footer.winfo_ismapped()
  click('精灵球')
  listing=next(c for c in descendants(pages[-1]) if isinstance(c,ttk.Treeview))
  assert len(listing.get_children())==len(names)+2
  listing.selection_set('1');click('使用选中头像')
  assert field.get()=='测试保留' and box.get()=='6'
  assert any('蛋' in c.cget('text') for c in descendants(form) if isinstance(c,ttk.Button))
  click('保存任务');assert len(pages)==2
  click('返回')
  sources[:]=[f'gba{i}' for i in range(6)]
  inputs=[c for c in descendants(form) if isinstance(c,ttk.Combobox)][3:]
  assert len(inputs)==6
  for c,source in zip(inputs,sources):
   c.set(source);calibrations[calkey('4 · 心金／魂银',source)]=[0,0,1,1]
  click('保存任务')
  assert not pages and tasks[0]['sources']==sources and tasks[0]['sprite']=='egg'
  assert tasks[0]['name']=='测试保留' and tasks[0]['rule']=='ds'
  assert len(GAMES)==12 and len(names)==905 and PLA not in GAMES
  assert PLA not in edit_games(None) and 'pla' not in [r for g in GAMES.values() for r in g.values()]
  original=tasks.pop()
  for game_name,old_method,rule in [(PLA,'野外／定点（仅进战）','pla'),(VC1,'野外与定点（仅计轮）','gb'),(BDSP,'野外／宝可追踪／地下／定点','bd')]:
   saved_task=dict(original,name='旧任务测试',game=game_name,method=old_method,rule=rule,generation=int(game_name[0]),counts=[73],sources=['gba0'])
   tasks[:]=[saved_task]
   calibrations[calkey(game_name,'gba0')]=[0,0,1,1]
   edit(saved_task)
   games_box,methods_box=[c for c in descendants(pages[-1].form) if isinstance(c,ttk.Combobox)][:2]
   assert games_box.get()==game_name and methods_box.get()==edit_method(saved_task)
   click('保存任务')
   assert not pages and saved_task['counts']==[73] and saved_task['rule']==rule
  tasks.clear()
  for game_name in (VC1,VC2,BDSP):
   for label_text,rule in GAMES[game_name].items():
    if rule=='custom':continue
    edit();form=pages[-1].form
    games_box,methods_box,num_box,first_source,*_=[c for c in descendants(form) if isinstance(c,ttk.Combobox)]
    assert PLA not in games_box.cget('values')
    games_box.set(game_name);games_box.event_generate('<<ComboboxSelected>>')
    assert label_text in methods_box.cget('values')
    methods_box.set(label_text);methods_box.event_generate('<<ComboboxSelected>>')
    next(c for c in descendants(form) if type(c)==ttk.Entry).insert(0,label_text)
    first_source.set('gba0');calibrations[calkey(game_name,'gba0')]=[0,0,1,1]
    click('保存任务')
    assert not pages and tasks[-1]['rule']==rule and tasks[-1]['game']==game_name
    tasks.clear()
  assert total_count(dict(counts=[2,3],rule='horde'))==25
  # Exercise the gates independently of the live game and the OBS connection.
  scene_bg=np.full((180,320,3),83,np.uint8)
  fade=np.zeros_like(scene_bg)
  commands=scene_bg.copy()
  commands[9:27,238:316]=commands[149:171,4:83]=242
  for y,color in zip((112,131,151,170),((56,65,215),(75,180,109),(38,178,216),(215,125,91))):
   commands[y-6:y+7,258:315]=color
  disc=scene_bg.copy()
  cv2.circle(disc,(160,72),72,(62,191,79),-1)
  cv2.circle(disc,(160,72),65,(246,246,246),-1)
  disc[65:91,147:173]=52;disc[149:174,63:255]=235
  def sequence(rule,steps):
   d=ResearchDetector(dict(rule=rule,generation=8))
   for frame,n,hits in steps:
    assert sum(bool(d.feed(frame)) for _ in range(n))==hits,rule
  sequence('bd',[(scene_bg,3,0),(commands,9,1),(scene_bg,36,0),(commands,8,0),
                 (fade,4,0),(scene_bg,4,0),(commands,3,1)])
  sequence('bd_start',[(commands,3,0),(disc,5,0),(disc,7,0),(fade,6,0),
                       (commands,8,1),(scene_bg,32,0),(commands,6,0)])
  vc=np.full_like(scene_bg,244)
  vc[58:111,30:69]=vc[16:62,203:255]=vc[114:117,153:295]=25
  vc[124:127,9:311]=vc[174:177,9:311]=vc[142:149,25:132]=25
  for generation in (1,2):
   detector=ResearchDetector(dict(rule='gb',generation=generation))
   for im,n,hits in ((scene_bg,3,0),(vc,8,1),(fade,3,0),(vc,10,0),(scene_bg,18,0),(vc,5,1)):
    sample=cv2.resize(im,(360,324),interpolation=cv2.INTER_NEAREST)
    assert sum(bool(detector.feed(sample)) for _ in range(n))==hits
  tasks.clear()
  for method_name in expected:
   edit();form=pages[-1].form
   games_box,methods_box,num_box,first_source,*_=[c for c in descendants(form) if isinstance(c,ttk.Combobox)]
   methods_box.set(method_name);methods_box.event_generate('<<ComboboxSelected>>')
   next(c for c in descendants(form) if type(c)==ttk.Entry).insert(0,method_name)
   first_source.set('gba0');calibrations[calkey(legacy,'gba0')]=[0,0,1,1]
   click('保存任务')
   restored=json.loads(db.read_text('utf8'))[-1]
   assert restored['method']==method_name and restored['generation']==3 and restored['game']==legacy
   assert restored['rule']=='legacy' and not restored['running']
  tasks.clear()
  # Sword/Shield: no result text required, even across back-to-back hatches.
  d8=ResearchDetector(dict(generation=8,rule='egg8'))
  coral=np.full((180,320,3),(146,153,246),np.uint8)
  egg8=coral.copy();cv2.ellipse(egg8,(160,88),(28,37),20,0,360,(236,243,247),-1)
  reveal=np.full_like(egg8,(118,225,246))
  flash=np.full_like(egg8,255)
  for seq,expected_hits in [
   ([reveal]*30+[coral]*6+[reveal]*6,0),
   ([egg8]*4+[flash]*3+[reveal]*2,1),
   ([reveal]*32+[flash]+[reveal]*4,0),
   ([egg8]*2+[reveal]*2,1),
   ([egg8]*4+[np.zeros_like(egg8)]*16+[reveal]*6,0)]:
   assert sum(d8.feed(frame) for frame in seq)==expected_hits
  # Both solo and online lobbies should arm only one encounter.
  lobby=np.full((180,320,3),245,np.uint8)
  for y in range(180):lobby[y,:round(215-.46*y)]=(85,65,235)
  boss=np.full_like(lobby,(50,15,80))
  boss[8:17,134:182]=224;boss[20:23,115:205]=(15,218,66)
  blank=np.zeros_like(lobby)
  draid=ResearchDetector(dict(generation=8,rule='raid'))
  def run_raid(seq):return sum(draid.feed(frame) for frame in seq)
  assert run_raid([boss]*4+[lobby]+[boss]*4)==0
  assert run_raid([lobby]*4+[blank]*40+[lobby]*3+[boss]+[blank]*3)==0
  assert run_raid([boss]*18+([blank]*32+[boss]*12)*4)==1
  assert run_raid([lobby]*3+[blank]*30+[boss]*20)==1
  assert run_raid([boss]*8+[blank]*40)==0
  legacy_grass=dict(rule='bw',method='深色草丛（按轮）',counts=[28,0])
  upgrade_grass(legacy_grass)
  assert total_count(legacy_grass)==28 and legacy_grass['doubles']==[0,0]
  edit();form=pages[-1].form
  games_box,methods_box,num_box,first_source,*_=[c for c in descendants(form) if isinstance(c,ttk.Combobox)]
  bw_game=next(game for game in GAMES if game.startswith('5 '))
  games_box.set(bw_game);games_box.event_generate('<<ComboboxSelected>>')
  methods_box.set(BW_GRASS);methods_box.event_generate('<<ComboboxSelected>>')
  num_box.set('2');num_box.event_generate('<<ComboboxSelected>>')
  app.update_idletasks()
  fields=[c for c in descendants(form) if type(c)==ttk.Entry and c.winfo_ismapped()]
  assert len(fields)==5
  fields[0].insert(0,'草丛测试');fields[1].delete(0,END);fields[1].insert(0,'28')
  for j,box in enumerate([c for c in descendants(form) if isinstance(c,ttk.Combobox)][3:5]):
   box.set(sources[j]);calibrations[calkey(bw_game,sources[j])]=[0,0,1,1]
  click('保存任务');g=tasks[-1]
  assert g['rule']=='bw_grass' and total_count(g)==28
  for lane_no,size in [(0,1),(1,1),(0,2)]:events.put(('hit',(g,lane_no,size)))
  pump();publish(g)
  assert e.obs.grass_text=='32'
  assert g['counts']==[30,1] and g['doubles']==[1,0] and total_count(g)==32
  assert str(widgets[g['id']][2].cget('text'))=='32'
  change(g,0,None)
  second=[c for c in descendants(pages[-1]) if type(c)==ttk.Entry][1]
  second.delete(0,END);second.insert(0,'2');click('保存轮数')
  assert total_count(json.loads(db.read_text('utf8'))[-1])==33
  edit(g);click('保存任务');assert total_count(g)==33
  d=ResearchDetector(g)
  blank=np.zeros((180,320,3),np.uint8)
  def meters(*rows):
   sample=blank.copy()
   for y in rows:
    sample[y-1:y+2,60:118]=(54,192,17)
    sample[y+3:y+5,20:124]=180
   return sample
  single=meters(40);pair=meters(29,51)
  sequence=[pair]*4+[blank]*10+[single]*20+[blank]*10+[meters(29)]*3+[pair]*8+[blank]*2+[pair]*30
  assert [d.group_size for sample in sequence if d.feed(sample)]==[1,2]
  tasks.clear();refresh()
  calibrations.pop(calkey('6 · X／Y','test-source'),None)
  probe=np.pad(np.full((216,360,3),120,np.uint8),((11,19),(23,7),(0,0)))
  calibrate('test-source',lambda:None,probe)
  click('确认并保存')
  assert read_calibration()==calibrations
  assert calibrated(probe,'test-source',6).min()==120
  saved_bounds=calibrations[calkey(legacy,'test-source')][:]
  for dark in (np.zeros_like(probe),probe//16,probe):
   assert calibrated(dark,'test-source',6).shape==(216,360,3)
   assert calibrations[calkey(legacy,'test-source')]==saved_bounds
  assert calibrated(probe,'different',6) is probe
  calibrate('test-source',lambda:None,probe)
  click('完整画面');click('恢复默认');click('确认并保存')
  other='6 · X／Y'
  assert calkey(other,'test-source') not in calibrations
  calibrate('test-source',lambda:None,probe,other)
  click('完整画面');click('确认并保存')
  assert read_calibration()[calkey(other,'test-source')]==[0,0,1,1]
  assert read_calibration()[calkey(legacy,'test-source')]==saved_bounds
  panel=page('校验')
  saved=[]
  img=np.random.default_rng(42).integers(0,256,size=(270,360,3),dtype=np.uint8)
  sample_region(panel,'gba0',4,saved.append,img)
  if len(pages)==2:
   view=next(c for c in descendants(pages[-1].form) if isinstance(c,Canvas))
   app.update_idletasks()
   view.event_generate('<Button-1>',x=30,y=50);view.event_generate('<B1-Motion>',x=133,y=116)
   click('使用框选区域')
   assert saved
   d=ResearchDetector(dict(rule='custom',generation=4,reference=saved[0]))
   for _ in range(5):assert not d.feed(np.zeros_like(img))
   assert not d.feed(img) and d.feed(img)
  else:raise AssertionError('region page')
  back()
  assert crypt(crypt(b'test'),True)==b'test'
  credentials=(4455,'test')
  events.put(('offline','test'));pump()
  assert retry_id is not None and not connected
  app.after_cancel(retry_id)
  for game,choices in GAMES.items():
   for rule in choices.values():
    if rule not in ('legacy','custom'):
     detector=ResearchDetector(dict(generation=int(game[0]),rule=rule))
     assert not detector.feed(np.zeros((270,360,3),np.uint8))
  assert not (rootdir/'failure').read_text('utf8')
  (rootdir/'passed').write_text('PASS');close()
 app.after(500,check)
elif test:
 def controls(parent):
  for child in parent.winfo_children():
   yield child
   yield from controls(child)
 def click_en(text):
  app.update_idletasks()
  next(c for c in controls(pages[-1]) if isinstance(c,ttk.Button) and text in c.cget('text')).invoke()
 assert len(names)==905 and names['1']=='Bulbasaur' and names['905']=='Enamorus'
 connected=True;sources[:]=['任务名'];tasks.clear()
 for size in ('880x670','760x510'):
  app.geometry(size);app.update()
  edit();form=pages[-1].form
  boxes=[c for c in controls(form) if isinstance(c,ttk.Combobox)]
  for index,game_key in enumerate(GAMES):
   boxes[0].current(index);boxes[0].event_generate('<<ComboboxSelected>>')
   assert boxes[0].get()==tr(game_key)!=game_key
   for j,key in enumerate(GAMES[game_key]):
    boxes[1].current(j);boxes[1].event_generate('<<ComboboxSelected>>')
    assert boxes[1].get()==tr(key)!=key
  app.update_idletasks();assert form.footer.winfo_ismapped()
  back()
 edit();form=pages[-1].form
 next(c for c in controls(form) if type(c)==ttk.Entry).insert(0,'历史记录')
 next(c for c in controls(form) if isinstance(c,ttk.Combobox) and tuple(c.cget('values'))==('任务名',)).set('任务名')
 calibrations[calkey(legacy,'任务名')]=[0,0,1,1]
 click_en('Poké Ball');click_en('Use icon');click_en('Save hunt')
 saved=json.loads(db.read_text('utf8'))[0]
 assert (saved['game'],saved['method'],saved['sources'],saved['name'])==(legacy,WILD,['任务名'],'历史记录')
 edit(saved);click_en('Save hunt')
 export();back();config();back()
 (rootdir/'english-passed').write_text('PASS')
 app.destroy();sys.exit()
elif settings.exists():
 try:connect(*json.loads(crypt(settings.read_bytes(),True)))
 except Exception:state.set('Check OBS settings' if english else '请重新配置连接')
threading.Thread(target=worker,daemon=True).start();pump();app.mainloop()
