"""Experimental encounter signals. One independent latch per OBS input."""
import cv2
import numpy as np

BW_GRASS='深色草丛（单打 1 只／双打 2 只）'
VC1='1 · 红／绿／蓝／皮卡丘'
VC2='2 · 金／银／水晶'
BDSP='8 · 晶灿钻石／明亮珍珠'
PLA='8 · 传说 阿尔宙斯'
VC_CHECK='御三家／定点领取（信息页）'
VC_WILD='野外／钓鱼／定点（仅计轮）'
BD_WILD='野外／钓鱼／宝可追踪／地下／定点'
GAMES={
 VC1:{VC_WILD:'gb',VC_CHECK:'stats1'},
 VC2:{'野外／钓鱼／头锤／定点':'gb',VC_CHECK:'stats2'},
 '3 · 宝石／火红叶绿':{},
 '4 · 钻石／珍珠／白金':{'野外／钓鱼／甜甜蜜／定点':'ds','宝可追踪（进战）':'ds','孵蛋（试验）':'egg4'},
 '4 · 心金／魂银':{'野外／钓鱼／头锤／碎岩／定点':'ds','孵蛋':'egg4'},
 '5 · 黑／白／黑２／白２':{'野外／现象／钓鱼／定点':'bw',BW_GRASS:'bw_grass'},
 '6 · X／Y':{'野外／连锁钓鱼／定点':'xy','群战（每轮 5 只）':'horde'},
 '6 · 欧米伽红宝石／阿尔法蓝宝石':{'野外／图鉴导航／钓鱼／定点':'oras','群战（每轮 5 只）':'horde'},
 '7 · 太阳／月亮／究极日月':{'野外／钓鱼／定点（进战）':'sm','定点领取':'gift7','仲间召唤（双血条）':'sos'},
 '7 · Let’s Go 皮卡丘／伊布':{'野外捕捉界面':'lg','定点对战':'lgfight'},
 '8 · 剑／盾':{'野外／钓鱼／定点':'sw','极巨大冒险（结算轮数）':'adventure','极巨团体战（进战）':'raid'},
 BDSP:{BD_WILD:'bd','御三家（首战）':'bd_start','定点领取（信息页）':'statsBD'}
}
for title,entries in GAMES.items():
 if title.startswith('2 '):entries['孵蛋（试验）']='egg2'
 if 'X／Y' in title:entries['御三家（三只同台计一轮）']='xy_start'
 if '心金' in title:entries['御三家（每次打开计一轮）']='starter'
 if '黑／白' in title:entries['孵蛋']='egg5'
 if title.startswith('6 '):entries['孵蛋']='egg6'
 if '太阳' in title:entries['孵蛋（试验）']='egg7'
 if '剑／盾' in title:entries['孵蛋']='egg8'
 if '晶灿' in title:entries['孵蛋']='eggBD'
CUSTOM='自选特征（孵蛋／领取／重置等）'
def edit_games(task):
 # Retired titles are available only when editing that particular saved task.
 if task and task.get('game')==PLA:
  return {**GAMES,PLA:{'野外／定点（仅进战）':'pla',CUSTOM:'custom'}}
 return GAMES

def edit_method(task):
 # Keep old labels in history and migrate only on explicit save.
 return {(VC1,'野外与定点（仅计轮）'):VC_WILD,
         (BDSP,'野外／宝可追踪／地下／定点'):BD_WILD}.get(
             (task.get('game'),task.get('method')),task.get('method','宝石野外遇敌'))

def upgrade_grass(t):
 # Old totals record rounds only. Never guess the number of past doubles.
 if t.get('rule')=='bw' and t.get('method')=='深色草丛（按轮）':
  t.update(rule='bw_grass',method=BW_GRASS)
 if t.get('rule')=='bw_grass':
  t.setdefault('doubles',[0]*len(t['counts']))

def grass_summary(t):
 return f"深色草丛  ·  {sum(t['counts'])} 轮  ·  其中双打 {sum(t['doubles'])} 轮"

def total_count(t):
 if t.get('rule')=='bw_grass':
  return sum(t['counts'])+sum(t.get('doubles',[]))
 return sum(t['counts'])*(5 if t.get('rule')=='horde' else 1)

def screen(im,gen):
 h,w=im.shape[:2]
 ratio={1:160/144,2:160/144,4:4/3,5:4/3,6:5/3,7:5/3}.get(gen,16/9)
 if gen in (4,5,6,7) and w/h<1.12:
  im=im[:round(w/ratio)]
 elif gen in (4,5,6,7) and w/h>2.35:
  im=im[:,:round(h*ratio)]
 elif gen in (1,2) and w/h>1.28:
  crop=round(h*ratio);x=(w-crop)//2;im=im[:,x:x+crop]
 return cv2.resize(im,(320,180),interpolation=cv2.INTER_AREA)

def green(im,x,y,w,h,length):
 b,g,r=cv2.split(im[y:y+h,x:x+w].astype(np.int16))
 mask=((g>100)&(g>r+26)&(g>b+9)).astype('uint8')
 # Long, thin HP bar with contrasting edges. Ignore the field behind it.
 edge=(mask[2:-2]==1)&((mask[:-4]==0)|(mask[4:]==0))
 return bool(cv2.morphologyEx(edge.astype('uint8'),cv2.MORPH_OPEN,np.ones((1,length),np.uint8)).any())

# 69 x 15 luminance reference from 10-01-21 at 8 s. Only the fixed HP
# instrument below the opponent name; neither species nor scenery is needed.
_ORAS_METER=cv2.imdecode(np.frombuffer(bytes.fromhex(
 '89504e470d0a1a0a0000000d49484452000000450000000f080000000097255dff0000020b4944415438118dc13d6b53'
 '511c07e0dfef9c73735f72f3d2343469d4761151d00aa2b4953a542a4e7e01474707c1d9af21b8e8ee27b06327451cb4'
 '383814b188565bd4264dd2e4e6de7bcedf283838dd3e0f1f6ebf6f2c0ff6779657f1ecdcadaf5b7dbbb1e95f5df9f8ca'
 'd9c37a52d5a3dbe683ac7d7e97a5bdf5b51b2f36bf872a5bbffbe44d0408c4dadc3aa7d8f162ab684c46c995161d2519'
 '8391925294ed7a95268fea9dfe6e6734f0f3ee46a8eda76f653d0cceee646500ced96c926499e18538f468903b963281'
 '80c650638ab6efa2809389502958e72739a6c250a543e74506d6396bf364384a635ea9686d7486991f2a0b398bc3613c'
 'bf4c149b6c1f389bdb7c783499e54a44ed23a92dbdddab77d4e91d392adff30482229c3c1f4a6a65fcd3b5793da00e30'
 'ae5e4e47a69bb7b6a3a4fae8a545b170e9f1a1cb7249bb5e9bab21b5cfb159fc3228c568ffea279d07af1d8a05979ef6'
 '5c964bdaabcdf35aac94afc6f9ccbe979451eeeab072b3451473075b13975a394ee6dabc58f39531f9485c348228156b'
 'd616886276afe76c6ed38139d5e242352e694d112a270015011282028473cebaec386d2eceb1e107254f0984f8433045'
 '802822005c9ebafac2991936b436542846fc8f020208e6175b559e27154e86c43fa4024065824ab3d9087807149c0829'
 'f84b29928a00b4f6a34a1c78bc4fe24404000121b5a708624a69e3954a46fd067233e3698793f9790000000049454e44'
 'ae426082'
),np.uint8),cv2.IMREAD_GRAYSCALE)

# Fixed HP instruments, without the species names. ORAS and XY skins.
_HORDE_METERS = (
 '6960279416058610613411433311863494222231cb223222222222222221111122233232222223333222321321323532'
 '422234414424433333333333332211114444444444444444444444333444444444444444334444444444444444332111'
 '443534344553347999999999999999999999999999999999999995444443211144484355784636bbbbbbbbbbbbbbbbbb'
 'bbbbbbbbbbbbbbbbbbbbba544444311144497775773647c99999999999999999999999999999999999999c5444443211'
 '44464344565437c88888888888888888888888888888888888888c544444321244353433443445abcccccccccccccccc'
 'ccccccccccccccccccccb854444432344433343333344467777777777777777777777777777777777777754444432235'
 '444444444444444444444444444444444444444444444444444444443332223522222222222222222222222222222222'
 '222222222222222222222222221123561111111111111111111111111111111111111111111111111111111111113456'
 '110000001111122111111122211122222222221112122222222222222234455632122221243333333333333343224433'
 '34334333333444443333344334555666',
 '1467766666666662c1666512216334324222504444245144432665310111111167422111111000000000000000000000'
 '000000000000000000000135201111115445224478862321112212222222222222222222222222111211111241111111'
 '23671166b4485237777777777777777777666666777777777766613122111111226a99a6b77a32377777777777777777'
 '7777777777777777777771211201111111672266b6642236666666666666666666666666666666666666612011011111'
 '11671266b212221222222222222222222222222222222222222221101001111111121122311111111111111111111111'
 '111111111111111111111001101111111222211121112111111111111111111111111111111111111111122101111111'
 '011111110111111111111111111111111111111111111111111111111111111111111111111111111111111111111111'
 '111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111'
 '111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111'
 '11111111111111111111111111111111',
)
def _decode_meter(text):
 raw=np.frombuffer(bytes.fromhex(text),np.uint8)
 return np.column_stack((raw>>4,raw&15)).reshape(14,64)*16
_HORDE_METERS=tuple(map(_decode_meter,_HORDE_METERS))

def horde_layout(gray):
 # Match one coherent three-over-two formation. A lone meter is insufficient.
 for meter in _HORDE_METERS:
  for x,y in ((150,10),(43,10),(256,10),(43,35),(256,35)):
   roi=gray[y-4:y+18,x-5:x+69]
   if cv2.matchTemplate(roi,meter,cv2.TM_CCOEFF_NORMED).max()<.67:break
  else:return True
 return False

def gameboy_signal(im,gray,kind):
 # Game Boy output is 160x144. Coordinates below refer to the common
 # 320x180 detector frame. Adapt to greyscale, green and GBC palettes.
 levels=cv2.resize(gray,(40,24),interpolation=cv2.INTER_AREA).ravel()
 white=float(np.partition(levels,864)[864])
 if white<136 or white-float(gray.min())<78:return False
 def paper(tile):return (tile>white*.76).mean()
 def line(tile):return (tile<white*.64).mean(axis=1).max()
 def vertical(tile):return (tile<white*.64).mean(axis=0).max()
 if kind=='stats1':
  # Lower-left stats box, upper-right HP gauge and trainer ID column.
  return (line(gray[29:48,202:289])>.72 and line(gray[77:91,15:132])>.70
          and vertical(gray[92:171,125:161])>.71 and gray[99:167,173:290].std()>20
          and gray[4:72,7:109].std()>17 and paper(gray)>.40)
 if kind=='stats2':
  # Japanese and international layouts place the pink experience panel
  # and the three coloured page tabs on different sides.
  b,g,r=cv2.split(im.astype(np.int16))
  pink=(r>g+18)&(b>g+15)&(r>115)
  if pink[89:170,168:308].mean()<.46:return False
  def tabs(y,x):
   lime=(g>r+12)&(g>b+30)
   cyan=(b>r+25)&(g>r+13)
   return (lime[y-8:y+9,x-11:x+12].sum()>14 and cyan[y-8:y+9,x+20:x+45].sum()>14)
  jp=(tabs(150,63) and pink[12:70,148:306].mean()>.45 and vertical(gray[15:164,105:121])>.72
      and line(gray[10:25,176:264])>.70 and gray[18:85,6:98].std()>24)
  en=(tabs(65,255) and pink[91:170,8:128].mean()>.44 and vertical(gray[84:168,139:153])>.72
      and line(gray[84:105,27:119])>.70 and gray[5:75,8:108].std()>22)
  return jp or en
 if paper(gray[129:171,18:302])<.57 or gray[133:166,16:201].std()<17:return False
 if line(gray[118:133,22:292])<.35 or line(gray[170:,22:292])<.34:return False
 if kind=='egg2':
  return (paper(gray[9:111,5:83])>.93 and paper(gray[9:111,237:315])>.93
          and gray[27:105,112:208].std()>23 and paper(gray[:115])>.72)
 # At the opening only, the back of the trainer and the party rack
 # share the screen. Reject the opposing trainer's second rack.
 return (paper(gray[:52,:142])>.90 and line(gray[13:45,23:128])<.66 and line(gray[109:121,160:290])>.69
         and gray[56:115,23:116].std()>27 and gray[7:72,181:287].std()>24
         and paper(gray[40:89,132:175])>.78)

def sinnoh_signal(im,gray,kind):
 b,g,r=cv2.split(im.astype(np.int16))
 if kind=='briefcase':
  # White disc with green rim over the open briefcase.
  rim=(g>r+34)&(g>b+13)
  return (rim[43:92,86:101].mean()>.19 and rim[43:92,219:234].mean()>.19
          and gray[14:46,77:99].mean()<153 and gray[14:46,222:242].mean()<153
          and (gray[22:110,114:206]>211).mean()>.44
          and gray[37:119,136:184].std()>26 and (gray[150:171,72:247]>194).mean()>.58)
 if kind=='statsBD':
  # First tab: green trainer data column, striped rows and yellow name strip.
  green=(g>r+35)&(g>b+10)&(g>107)
  gold=(r>b+65)&(g>b+38)&(r>151)
  return (green[24:92,13:60].mean()>.59 and gold[14:29,176:290].mean()>.43
          and (gray[24:91,73:151]>176).mean()>.62
          and gray[13:100,60:84].std()>26 and (b[39:115,173:203]>r[39:115,173:203]+30).mean()>.55)
 if kind=='eggBD':
  # Golden halo on both sides, with a centred, narrow hatch result box.
  gold=(r>159)&(g>112)&(g>b+29)&(r>b+52)
  return (gold[18:127,12:78].mean()>.61 and gold[18:127,242:308].mean()>.61
          and gold[151:174,10:44].mean()>.55 and gold[151:174,276:310].mean()>.55
          and (gray[149:171,74:240]>187).mean()>.67 and gray[148:171,69:193].std()>21
          and gray[45:138,121:199].std()>13)
 # Four stacked commands. Check the opponent and player panels too;
 # a plain white text box is shared with the overworld and cannot count.
 if not ((gray[9:27,238:316]>173).mean()>.43 and (gray[149:171,4:83]>173).mean()>.40):return False
 for y,mask in ((112,(r>g+40)&(r>b+28)),(131,(g>r+28)&(g>b+35)),
                (151,(r>b+53)&(g>b+38)),(170,(b>r+36)&(b>g+25))):
  if mask[y-6:y+7,258:315].mean()<.44:return False
 return True

def signal(im,kind,ref=None):
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 def mean(x,y,w,h):return gray[y:y+h,x:x+w].mean()
 def texture(x,y,w,h):return gray[y:y+h,x:x+w].std()
 def hp(x,y,w,h,n):return green(im,x,y,w,h,n)
 def dark(x,y,w,h):return (gray[y:y+h,x:x+w]<66).mean()
 def pale(x,y,w,h):return (gray[y:y+h,x:x+w]>195).mean()
 def colored(x,y,w,h,channel,amount=24):
  tile=im[y:y+h,x:x+w].astype(np.int16)
  return (tile[:,:,channel]-tile[:,:,(channel+2)%3]>amount).mean()
 if kind=='custom':
  if ref is None:return False
  x,y,tpl=ref;h,w=tpl.shape
  roi=gray[max(0,y-3):y+h+3,max(0,x-3):x+w+3]
  return cv2.matchTemplate(roi,tpl,cv2.TM_CCOEFF_NORMED).max()>.84 and roi.std()>6
 if kind in ('gb','stats1','stats2','egg2'):return gameboy_signal(im,gray,kind)
 if kind in ('bd','bd_start','briefcase','statsBD','eggBD'):return sinnoh_signal(im,gray,kind)
 if kind=='ds':
  return hp(49,32,83,16,39) and texture(6,23,126,18)>22 and texture(38,35,88,14)>31
 if kind=='starter':
  # HGSS: the capture card can render the dome neutral grey.
  # Require the curved rim, a bright plinth and actual detail over its centre.
  rim=(mean(132,31,56,10)>mean(132,49,56,12)+16 and
       mean(70,68,22,15)>mean(103,68,20,15)+14 and
       mean(226,68,22,15)>mean(197,68,20,15)+14)
  detail=np.abs(np.diff(gray[54:104,117:203].astype(np.int16),axis=1))
  return ((rim or colored(16,15,285,102,0,11)>.69) and (detail>24).sum()>48
          and texture(15,139,285,37)>16 and mean(5,52,40,55)<177 and mean(260,52,40,55)<177
          and mean(103,104,110,20)>mean(10,92,32,15)+42 and mean(98,100,117,26)>135 and not hp(49,32,83,16,39)
          and abs(mean(32,52,31,39)-mean(250,52,31,39))<35)
 if kind=='egg5':
  return (mean(5,0,310,19)<28 and colored(12,36,66,94,0,30)>.81 and
          colored(236,36,66,94,0,30)>.81 and mean(12,109,80,21)>150
          and pale(6,140,305,32)>.63 and texture(104,50,114,76)>24)
 if kind=='egg8':return hatch8_phase(im)==2
 if kind=='egg6':
  gold=((im[23:129,31:283,2].astype(float)-im[23:129,31:283,0]>35).mean()>.59 and mean(36,15,241,109)>125)
  if not gold:return False
  return mean(40,145,240,25)<184 and texture(21,139,278,36)>15
 if kind=='egg4':
  return (mean(10,4,290,20)<165 and colored(9,41,51,52,1,13)>.72 and colored(260,41,48,52,1,13)>.72
          and mean(20,108,43,22)>187 and mean(256,106,39,24)>187
          and pale(27,143,249,29)>.55 and texture(118,67,86,68)>18)
 if kind=='bw':
  return ((hp(30,30,102,20,38) and texture(12,29,129,19)>34) or
          ((dark(10,144,270,30)>.68 and colored(0,169,308,10,1,14)>.44 or (mean(10,145,240,27)<115 and mean(20,105,240,19)>148 and texture(1,145,185,26)>37))
           and pale(6,141,175,30)>.025 and dark(0,120,320,10)<.68))
 if kind=='horde':return horde_layout(gray)
 if kind=='xy_start':
  # Chespin, Fennekin and Froakie, in order, on the pale platform.
  b,g,r=cv2.split(im.astype(np.int16))
  leaf=(g>r+12)&(g>b+33)
  fire=(r>g+33)&(r>b+52)
  water=(b>r+34)&(g>r+20)
  return (mean(4,37,32,43)>164 and mean(282,37,32,43)>164
          and mean(56,141,210,32)>142 and texture(115,48,86,72)>31
          and leaf[29:74,37:117].mean()>.042 and fire[36:84,116:202].mean()>.065
          and water[51:122,198:271].mean()>.085)
 if kind=='oras':
  region=gray[:43,225:]
  return cv2.matchTemplate(region,_ORAS_METER,cv2.TM_CCOEFF_NORMED).max()>=.76
 if kind=='xy':
  # PC selection: nearly uniform mint scanlines across the upper panel.
  # Check the green/blue tint too, so a featureless blue battle sky passes.
  panel=im[36:116,22:298].astype(np.float32)
  b,g,r=panel.mean(axis=(0,1))
  if g>r+9 and b>r+5 and g>105 and panel.std(axis=1).mean()<9:
   return False
 if kind=='xy':
  # Require an actual saturated HP strip, not foliage above dialogue.
  b,g,r=cv2.split(im[10:34,205:320].astype(np.int16))
  strip=((g>r+43)&(g>b+25)&(g>113)).sum(axis=1).max()>=31
  return (strip and hp(205,4,115,36,35) and texture(217,2,97,28)>30 or
          (texture(12,149,155,14)>23 and pale(10,161,295,14)<.07 and colored(5,151,300,18,0,50)<.45 and np.mean(gray[164:176].std(axis=1))<29
           and np.percentile(gray[151:162,:170],98)>186 and
           np.mean(np.max(np.abs(np.diff(gray[136:149].astype(float),axis=0)),axis=0)>26)>.58))
 if kind=='gift7':
  # Repeated chevrons on both sides of the received Pokemon, no name/OCR.
  if im[135:175,:75,1].mean()<155 or im[135:175,:75,1].mean()<im[75:105,:75,1].mean()+8:return False
  for x in (6,195):
   tile=gray[30:82,x:x+38]
   b,g,r=im[20:116,x:x+94].mean(axis=(0,1))
   if min(b,g)-r<48 or b<115 or not 6<tile.std()<38:return False
   nearby=gray[44:68+52,x+65:x+104+24]
   if cv2.matchTemplate(nearby,tile,cv2.TM_CCOEFF_NORMED).max()<.63:return False
  center=gray[43:134,107:213]
  return texture(107,43,106,91)>17 and (np.abs(np.diff(center.astype(np.int16),axis=1))>28).sum()>38
 if kind=='sm':
  # The entry banner has a cyan rim, dark trough and blue lower edge.
  # Once the enemy HP bar appears, similar banners belong to battle actions.
  if hp(225,0,95,25,28) or pale(6,149,166,14)<.008:return False
  rim,mid,base=[im[y:y+4,172:300].mean(axis=(0,1)) for y in (148,161,176)]
  return (rim[1]>mid[1]+14 and rim[0]>mid[0]+16 and base[0]>mid[0]+23
          and base[0]>base[1]+44 and mid.mean()<68 and texture(6,149,166,14)>20)
 if kind=='sos':
  return ((hp(55,0,146,38,23) or hp(201,0,119,38,23))
          and dark(98,4,93,21)<.58 and texture(100,1,90,24)>23 and texture(206,0,99,25)>18
          and colored(90,4,100,18,0,10)>.17 and colored(202,4,96,18,0,10)>.17)
 if kind=='lg':
  return (pale(12,121,49,55)>.39 and texture(10,119,50,59)>26
          and colored(247,5,70,34,0,32)>.65 and pale(250,6,64,30)>.025)
 if kind=='lgfight':
  return hp(253,2,67,22,30) and hp(0,156,72,24,30)
 if kind=='pla':
  return (dark(107,0,153,21)>.78 and dark(78,161,228,18)>.67 and
          colored(24,160,44,15,0,14)>.32 and texture(24,160,44,18)>22)
 if kind=='adventure':
  return (colored(4,40,58,110,2,24)>.72 and dark(158,12,159,18)>.74
          and pale(20,157,276,14)>.80 and texture(181,53,107,80)>43)
 if kind=='raid':return raid_boss(im)
 if kind=='sw':
  return (hp(218,5,102,28,40) and pale(213,3,104,21)>.32 and pale(258,120,55,55)>.25 and
          texture(218,4,94,24)>30)
 return False

def hatch7_phase(frame):
 # The cyan checkerboard persists as the orange sky turns yellow on reveal.
 # Sample away from the model, particles and dialogue.
 b,g,r=frame[10:40].mean(axis=(0,1))
 if r<205 or r-b<49 or g<116:return 0
 floor=frame[163:176]
 fb,fg,fr=floor.mean(axis=(0,1))
 if min(fb,fg)-fr<55 or abs(fb-fg)>55:return 0
 light=floor[:,:,1].mean(axis=0).reshape(16,20).mean(axis=1)
 if light[[1,5,6,11,12]].mean()-light[[3,4,8,9,10]].mean()<15:return 0
 if r-g>32:return 1
 if g>208 and r-g<28:return 2
 return 0

def raid_lobby(frame):
 # At 320x180 the red/white divider runs from x=215 to x=132.
 # Read both sides of its slope away from the raid silhouette and buttons.
 def red(tile):
  b,g,r=tile.astype(np.int16).transpose(2,0,1)
  return (r>135)&(r-g>62)&(r-b>54)
 if red(frame[28:105:4,107:154:4]).mean()<.72:return False
 for y,x in ((23,204),(65,185),(107,165)):
  band=frame[y-7:y+7:2]
  if red(band[:,x-33:x-9:2]).mean()<.74:return False
  right=band[:,x+9:x+33:2].astype(np.int16)
  if ((right.min(2)>148)&(np.ptp(right,axis=2)<59)).mean()<.68:return False
 return True

def raid_boss(frame):
 # A thin, near-full green meter below a bright, centred raid boss name.
 # Avoid the message box, ally panels, OBS counters and species artwork.
 if not green(frame,102,11,116,22,73):return False
 title=frame[4:20,111:209]
 return bool((title.min(2)>149).sum()>44 and title.std()>30)

def hatch8_phase(frame):
 # Sword/Shield: pale egg on coral, then the golden reveal. The result
 # dialogue at the bottom can be dismissed between two OBS samples.
 sides=np.stack((frame[20:138:3,12:86:3],frame[20:138:3,234:308:3])).astype(np.int16)
 b,g,r=sides.transpose(3,0,1,2)
 coral=(r>135)&(r-g>32)&(r-b>32)&(np.abs(g-b)<50)
 if coral.mean(axis=(1,2)).min()>.58:
  # Require a pale centre distinct from both sides, not a flat red screen.
  centre=frame[42:122:2,122:198:2].min(axis=2)
  threshold=max(125,sides.min(axis=3).mean()+26)
  if (centre>threshold).mean()>.22:return 1
 gold=(r>150)&(g>120)&(g-b>33)&(r-b>43)&(np.abs(r-g)<64)
 if gold.mean(axis=(1,2)).min()>.58:return 2
 return 0

def grass_size(frame):
 # On the 320x180 normalized upper screen, a single panel occupies the
 # midpoint between the pair. Check the green meter, silver base and trim.
 roi=frame[20:66,:132].astype(np.int16)
 b,g,r=cv2.split(roi[:,64:108])
 green=((g>95)&(g>r+47)&(g>b+35)).sum(axis=1)
 def panel(y):
  for row in range(y-20-4,y-20+5):
   if green[row]<36:continue
   base=roi[row+3:row+6,24:114]
   silver=(base.min(axis=2)>112)&(base.max(axis=2)-base.min(axis=2)<42)
   if silver.sum(axis=1).max()<70:continue
   if roi[row+5:row+9,24:114].mean(axis=(1,2)).min()<93:return row
  return None
 top=panel(29);bottom=panel(51)
 if top is not None or bottom is not None:
  return 2 if top is not None and bottom is not None and 20<=bottom-top<=25 else 0
 return int(panel(40) is not None)

class ResearchDetector:
 def __init__(self,t):
  self.group_size=1;self.candidate=0
  self.kind=t['rule'];self.gen=t['generation'];self.ref=None
  if self.gen==7 and self.kind=='egg6':self.kind='egg7'  # saved tasks
  if self.kind=='xy' and '欧米伽' in t.get('game',''):self.kind='oras'
  if self.kind=='custom':
   x,y,w,h,data=t['reference']
   self.ref=x,y,np.frombuffer(bytes.fromhex(data),np.uint8).reshape(h,w)
  self.clear=0;self.visible=0;self.ready=False;self.black=0;self.lock=0;self.counted=False
 def feed(self,image):
  if self.kind in ('xy','oras','horde','gift7'):
   h,w=image.shape[:2]
   margin=(h-round(w*.6))//2
   # 3DS upper screen is 400:240. A resized capture window can
   # have arbitrary symmetric padding, not only a 4:3 outer frame.
   padded=(1.15<w/h<1.666 and margin>=2) if self.kind in ('horde','gift7') else (1.26<w/h<1.42)
   if padded and image[:margin//2].mean()<18 and image[-(margin//2):].mean()<18:
    image=image[margin:margin+round(w*.6)]
  frame=screen(image,self.gen)
  if self.kind=='bd_start':
   # A cancelled choice or a later wild encounter must not start a hunt.
   if not self.ready:
    self.visible=self.visible+1 if signal(frame,'briefcase') else 0
    if self.visible>=2:self.ready=True;self.visible=0
    return False
   self.visible=self.visible+1 if signal(frame,'bd_start') else 0
   if self.visible<2:return False
   self.ready=False;self.visible=0
   return True
  if self.kind=='bd':
   # The command menu returns after each move. Re-arm only after a fade
   # out and a visible non-menu scene, never on elapsed battle time.
   if signal(frame,'bd'):
    self.visible+=1;self.clear=self.black=0
    if self.ready and self.visible==2:
     self.ready=False;self.counted=True
     return True
   else:
    self.visible=0
    if frame.mean()<24:
     self.black+=1;self.clear=0
    else:
     self.clear+=1
     if self.clear>=2 and (not self.counted or self.black>=1):self.ready=True
   return False
  if self.kind in ('gb','stats1','stats2','statsBD','eggBD','egg2'):
   # The intro rack, summary page or hatch result stays up until dismissed.
   # Wait for a real absence, even when the page flickers during a fade.
   if signal(frame,self.kind):
    self.clear=0;self.visible+=1
    if self.ready and self.visible==2:
     self.ready=False;self.counted=True
     return True
   else:
    self.visible=0;self.clear+=1
    if self.clear>=(12 if self.counted else 2):self.ready=True
   return False
  if self.kind=='raid':
   # A fresh lobby is the only event that re-arms a counted raid.
   # Box selection, loading, battle camera cuts and results never count.
   if not self.ready:
    self.visible=self.visible+1 if raid_lobby(frame) else 0
    if self.visible>=2:
     self.ready=True;self.visible=0
    return False
   self.visible=self.visible+1 if raid_boss(frame) else 0
   if self.visible<2:return False
   self.ready=False;self.visible=0
   return True
  if self.kind=='bw_grass':
   size=grass_size(frame)
   if not size:
    self.visible=0;self.clear+=1
    # Require time away from the battle HUD before counting again.
    if self.clear>=(8 if self.counted else 3):self.ready=True
    return False
   self.clear=0
   self.visible=self.visible+1 if size==self.candidate else 1
   self.candidate=size
   if self.visible<2 or not self.ready:return False
   self.group_size=size;self.ready=False;self.counted=True
   return True
  if self.kind=='gift7':
   # Registration and the destination prompt can bring the same model back.
   # Keep the latch through the green registration animation and short fades.
   if signal(frame,self.kind):
    self.visible+=1;self.clear=0
    if self.ready and self.visible==2:
     self.ready=False;self.counted=True
     return True
   else:
    self.visible=0
    b,g,r=frame.mean(axis=(0,1))
    registration=g>135 and g>r+45 and g>b+24
    self.clear=0 if registration and self.counted else self.clear+1
    if self.clear>=(12 if self.counted else 2):self.ready=True
   return False
  if self.kind in ('oras','horde'):
   # Arm outside battle. After a count, wait for a scene transition
   # rather than a cooldown: the bar can disappear during a move.
   if signal(frame,self.kind):
    self.visible+=1;self.clear=self.black=0
    if self.ready and self.visible==2:
     self.ready=False;self.counted=True
     return True
   else:
    self.visible=0;self.clear+=1
    self.black=self.black+1 if frame.mean()<32 else 0
    if self.black>=2 or (not self.counted and self.clear>=3):self.ready=True
   return False
  if self.kind=='egg8':
   phase=hatch8_phase(frame)
   if phase==1:
    self.clear=0
    self.visible=self.visible+1 if self.candidate==1 else 1
    if self.visible>=2:self.ready=True
   elif phase==2 and self.ready:
    self.clear=0
    self.visible=self.visible+1 if self.candidate==2 else 1
    if self.visible>=2:
     self.ready=False;self.visible=self.candidate=0
     return True
   else:
    self.visible=0;self.clear+=1
    # Keep the egg through the white flash but expire interrupted hatches.
    if self.clear>=12:self.ready=False
   self.candidate=phase
   return False
  if self.kind=='egg7':
   phase=hatch7_phase(frame)
   if phase==1:
    self.visible+=1;self.clear=0
    if self.visible>=2:self.ready=True
   elif phase==2:
    self.visible=0;self.clear=0
    if self.ready:
     self.ready=False
     return True
   else:
    self.visible=0;self.clear+=1
    # Allow a short white flash between the egg and the reveal.
    if self.clear>=10:self.ready=False
   return False
  if self.kind=='sm':
   # Bright entry transitions can corroborate a short two-line announcement.
   # Other entries (e.g. stationary battles) need two matching samples.
   if frame.mean()<12:
    self.black+=1;self.lock=0;self.visible=0
    if self.black>=3:self.counted=False
    return False
   self.black=0
   if self.counted:return False
   self.lock=16 if frame.mean()>225 else max(0,self.lock-1)
   if not signal(frame,'sm'):
    self.visible=0;self.ready=True
    return False
   self.visible+=1
   second_line=(cv2.cvtColor(frame[166:178,6:166],cv2.COLOR_BGR2GRAY)>175).sum()>24
   if self.ready and (self.visible>=2 or (self.lock and second_line)):
    self.counted=True;self.visible=0;self.ready=False
    return True
   return False
  hit=signal(frame,self.kind,self.ref)
  self.lock=max(0,self.lock-1)
  if not hit:
   self.visible=0;self.clear+=1
   self.black=self.black+1 if frame.mean()<12 else 0
   short=self.kind in ('custom','sos') or not self.counted
   if self.clear>=(3 if short else 16) or self.black>=2:
    self.ready=True
   return False
  self.visible+=1;self.clear=0;self.black=0
  if self.visible==1 and self.lock:self.ready=False
  if self.visible<2 or not self.ready or self.lock:return False
  self.ready=False;self.counted=True
  self.lock=7 if self.kind in ('custom','sos') else 22
  return True
