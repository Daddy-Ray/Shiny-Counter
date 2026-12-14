"""Local OBS encounter counter prototype. Python 3 + OpenCV + numpy."""
import base64, hashlib, io, json, os, socket, struct, threading, time, uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'unused.json'
lock=threading.RLock()
tasks=[]
for task in tasks: task['running']=False
status='尚未连接 OBS'
obs=None
detectors={}

def save():
    temp=DATA.with_suffix('.tmp')
    temp.write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,DATA)

class OBS:
    def __init__(self,port,password):
        self.s=socket.create_connection(('127.0.0.1',port),timeout=5)
        key=base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(('GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: '+key+'\r\n\r\n').encode())
        header=b''
        while not header.endswith(b'\r\n\r\n'): header+=self.exact(1)
        accept=base64.b64encode(hashlib.sha1((key+'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
        if b' 101 ' not in header or accept not in header: raise RuntimeError('WebSocket 握手失败')
        hello=self.recv()['d']; auth=hello.get('authentication'); identify={'rpcVersion':1,'eventSubscriptions':0}
        if auth:
            secret=base64.b64encode(hashlib.sha256((password+auth['salt']).encode()).digest()).decode()
            identify['authentication']=base64.b64encode(hashlib.sha256((secret+auth['challenge']).encode()).digest()).decode()
        self.send({'op':1,'d':identify})
        if self.recv()['op']!=2: raise RuntimeError('OBS 身份验证失败')
    def exact(self,n):
        b=b''
        while len(b)<n:
            a=self.s.recv(n-len(b))
            if not a: raise ConnectionError('OBS 连接已关闭')
            b+=a
        return b
    def frame(self,op,payload):
        mask=os.urandom(4); n=len(payload)
        head=bytes([128|op,128|min(n,126)]) if n<65536 else bytes([128|op,255])+struct.pack('!Q',n)
        if 126<=n<65536: head=bytes([128|op,254])+struct.pack('!H',n)
        self.s.sendall(head+mask+bytes(v^mask[i%4] for i,v in enumerate(payload)))
    def send(self,value): self.frame(1,json.dumps(value).encode())
    def recv(self):
        chunks=b''
        while True:
            a,b=self.exact(2); n=b&127
            if n==126: n=struct.unpack('!H',self.exact(2))[0]
            elif n==127: n=struct.unpack('!Q',self.exact(8))[0]
            mask=self.exact(4) if b&128 else None; p=self.exact(n)
            if mask: p=bytes(v^mask[i%4] for i,v in enumerate(p))
            if a&15==8: raise ConnectionError('OBS 拒绝连接或密码错误')
            if a&15==9: self.frame(10,p); continue
            if a&15==10: continue
            chunks+=p
            if a&128: return json.loads(chunks)
    def call(self,kind,**data):
        # The socket can accept clients before OBS finishes loading a scene.
        # Only retry an explicit NotReady response, never a lost reply.
        for attempt in range(13):
            d=self._request(kind,data)
            status=d['requestStatus']
            if status['result']: return d.get('responseData') or {}
            if status.get('code')!=207 or attempt==12:
                raise RuntimeError(status.get('comment','OBS 请求失败'))
            time.sleep(.25)
    def _request(self,kind,data):
        rid=uuid.uuid4().hex
        self.send({'op':6,'d':{'requestType':kind,'requestId':rid,'requestData':data}})
        while True:
            r=self.recv()
            if r['op']==7 and r['d']['requestId']==rid:
                return r['d']

class TextSourceUnavailable(RuntimeError):
    pass


def text_kind_key(kind):
    # obs-websocket expects the exact versioned ID, not a display name.
    if not isinstance(kind, str):
        return (0, 0)
    for priority, base in ((2, 'text_gdiplus'), (1, 'text_ft2_source')):
        if kind == base:
            return (priority, 0)
        suffix = kind.removeprefix(base + '_v')
        if suffix != kind and suffix.isascii() and suffix.isdecimal():
            return (priority, int(suffix))
    return (0, 0)


def text_input_kind(client):
    kinds = client.call('GetInputKindList', unversioned=False)['inputKinds']
    chosen = max(kinds, key=text_kind_key, default=None)
    if not text_kind_key(chosen)[0]:
        raise TextSourceUnavailable('OBS 没有提供可用的文字来源。请在 OBS 的「来源」中点「＋」，检查是否有「文本 (GDI+)」或「文本 (FreeType 2)」。若都没有，请检查 OBS 安装是否完整。')
    return chosen


class Detector:
    panel=cv2.imdecode(np.fromfile(ROOT/'enemy_panel.png', dtype=np.uint8), cv2.IMREAD_COLOR)
    panel_mask=cv2.imdecode(np.fromfile(ROOT/'enemy_panel_mask.png', dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    def __init__(self): self.armed=False; self.field=0; self.battle=0; self.last_features={}
    def feed(self,image):
        # Black padding only; window decorations/overlays require a clean source.
        mask=np.max(image,2)>25; ys,xs=np.where(mask)
        if len(xs)<100:
            self.field=self.battle=0
            return False
        cropped=image[ys.min():ys.max()+1,xs.min():xs.max()+1]
        # Never stretch a black encounter wipe into a full-height game screen.
        if not 1.35<cropped.shape[1]/cropped.shape[0]<1.7:
            self.field=self.battle=0
            return False
        a=cv2.resize(cropped,(240,160))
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
        is_field=not frame and panel_score>.12 and texture>.12 and coverage>.9 and (left<.15 or interior<.2)
        self.last_features=dict(frame=bool(frame),panel_score=panel_score,field=bool(is_field),battle=bool(is_battle))
        self.field=self.field+1 if is_field else 0
        self.battle=self.battle+1 if is_battle else 0
        if self.field>=2: self.armed=True
        if self.battle>=2 and self.armed:
            self.armed=False; return True
        return False

def publish(task):
    name='ShinyCounter '+task['id'][:8]
    text=task['name']+'：'+str(sum(task['counts']))
    try: obs.call('SetInputSettings',inputName=name,inputSettings={'text':text},overlay=True)
    except RuntimeError:
        scene=obs.call('GetCurrentProgramScene')['currentProgramSceneName']
        obs.call('CreateInput',sceneName=scene,inputName=name,inputKind=text_input_kind(obs),inputSettings={'text':text},sceneItemEnabled=True)


