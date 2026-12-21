#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=${MOWER_DOMAIN:-48}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
exec /usr/bin/python3 - "$@" <<'PY'
import os, sys, json, math, time, threading, webbrowser, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HTML=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ME48B · Autonomous Lawn Mower</title>
<style>
*{box-sizing:border-box}body{background:#0c171f;color:#f3f7f8;font:15px system-ui;margin:0}main{max-width:1150px;margin:auto;padding:16px}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:8px}header{padding:0 0 15px}strong{font-size:18px}small,.muted{color:#b1c6cd}small{font-size:12px}header b,#live{color:#71efc7}#live{font: bold 13px monospace}
.layout{display:grid;grid-template-columns:minmax(300px,1.05fr) minmax(325px,1fr);gap:14px}
.card{border:1px solid #2a404c;background:#13242f;border-radius:15px;padding:16px}
section{display:grid;gap:12px;align-content:start}h1{font-size:clamp(22px,3vw,31px);margin:6px 0}h3{font-size:14px;margin:0;color:#c6d6de;font-weight:500}
#goal{color:#77dbff;font-weight:650;margin:10px 0 0}#detail{margin-top:6px;font-size:13px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}.big{font-size:clamp(23px,3vw,32px);font-variant-numeric:tabular-nums;font-weight:650;margin:6px 0}
.bar{height:7px;background:#2b4351;overflow:hidden;border-radius:6px}.bar i{display:block;height:100%;background:#60e6ab}#fill{background:#66c7ff}
.item{padding:10px 0;border-bottom:1px solid #29414f}.item:last-child{border:0;padding-bottom:0}.item b{font-variant-numeric:tabular-nums;text-align:right}
canvas{display:block;width:100%;height:100%;position:absolute;inset:0}.frame{position:relative;height:clamp(430px,67vh,810px);margin:10px auto}
.legend{font-size:12px;display:flex;gap:6px 13px;flex-wrap:wrap;color:#cadce3}.legend span{white-space:nowrap}
#hint{font-size:12px;margin-top:9px;color:#b1c6cd;min-height:18px}#events{font:14px monospace;line-height:1.8;color:#c5dae2}#events b{color:#6ae0cc}
#code{font:13px monospace;color:#82e8c7}input{accent-color:#71efc7}label{font-size:13px}footer{margin-top:10px;line-height:1.5;font-size:12px;color:#a1b8c2}
@media(max-width:720px){.layout{grid-template-columns:1fr}main{padding:9px}.card{padding:12px}.frame{height:53vh}section{display:contents}.task,.two{order:-1}header{flex-wrap:wrap}}
</style>
<main><header><strong><b>ME48B</b> &nbsp; Autonomous Lawn Mower</strong><div id="live">Connecting…</div></header>
<div class="layout"><div class="card"><div class="row"><strong>Grass map</strong><label><input id="order" type="checkbox" checked> Target order</label></div>
<div class="frame"><canvas id="field"></canvas></div>
<div class="legend"><span style="color:#72e8ae">■ Short grass</span><span style="color:#ff9e39">■ Overgrown cell</span><span style="color:#61ffed">■ Cut in last 18 s</span><span style="color:#ffba52">□ Target patch</span><span style="color:#78dbff">━ Nav2 path</span><span>➤ Robot</span><span style="color:#ff8a91">● LiDAR person candidate</span><span>◎ Goal</span><span>┄ Trail</span></div>
<div id="hint">Hover over the lawn to see the grass height.</div></div>
<section><div class="card task"><div id="code">ROS 2 · JAZZY</div><h1 id="task">Waiting for data</h1><div id="goal"></div><div class="muted" id="detail"></div></div>
<div class="two"><div class="card"><h3>Battery</h3><div class="big" id="soc">—</div><div class="bar"><i id="power"></i></div></div><div class="card"><h3>Grass collection bin</h3><div class="big" id="bin">—</div><div class="bar"><i id="fill"></i></div></div></div>
<div class="card">
<div class="row item"><h3>Overgrown patches (targets)</h3><b id="count"></b></div>
<div class="row item"><h3>Area below 8 cm</h3><b id="short"></b></div>
<div class="row item"><h3>Blade command</h3><b id="blade"></b></div>
<div class="row item"><h3>Nearest person candidate · blade limit 1.65 m</h3><b id="near"></b></div>
<div class="row item"><h3>Position · x, y</h3><b id="pos"></b></div>
<div class="row item"><h3>Active target patch</h3><b id="target">—</b></div></div>
<div class="card"><h3>Human safety</h3>
<div class="row item"><h3>Blade status</h3><b id="bstat">—</b></div>
<div class="row item"><h3>Drive guard</h3><b id="guard">—</b></div>
<div class="row item"><h3>Body-to-person clearance (LiDAR)</h3><b id="clear">—</b></div></div>
<div class="card"><h3>Visual docking · camera measurement</h3>
<div class="row item"><h3>Station · marker ID</h3><b id="dockid">—</b></div>
<div class="row item"><h3>Distance / lateral / heading error</h3><b id="dockerr">—</b></div>
<div class="row item"><h3>Phase / result</h3><b id="dockres">—</b></div></div>
<div class="card"><h3>Gazebo grass synchronisation</h3><b id="vsync">—</b></div>
<div class="card"><h3>Mission events and recovery messages</h3><div id="mevents" class="muted">None</div></div>
<details class="card" id="cam"><summary style="cursor:pointer">Front camera · live image</summary>
<img id="photo" alt="Waiting for camera data" style="width:100%;max-height:240px;object-fit:contain;margin-top:8px"></details>
<div class="card"><h3>Recent mission state changes · simulation seconds</h3><div id="events"></div></div>
<footer>Charging and unloading station positions belong to the ME48B demo map. Numbers show the order of the latest route. Grass colours come from 0.5 m cells; the white frame marks the active patch and orange frames mark overgrown patch averages. The outer 2 m ring is a non-mowing boundary margin. Detected candidates are not a head count.</footer></section></div></main>
<script>
const $=id=>document.getElementById(id),c=$('field'),g=c.getContext('2d'),put=(id,s)=>$(id).textContent=s;
let D={},w,h,u,mouse;
const names={WAIT_SYSTEM:'Starting up systems',PLAN:'Planning route',GOTO_PATCH:'Navigating to mowing area',MOW_PATCH:'Mowing',GOTO_STATION:'Navigating to station',DOCK:'Visual docking',SERVICE:'At station',UNDOCK:'Undocking',STANDBY:'Ready – Awaiting new targets',STRANDED:'Mission stopped · check the log'};
const coord=p=>p?p.slice(0,2).map(x=>x.toFixed(1)).join(', ')+' m':'—',pct=n=>n==null?'—':'%'+(n*100).toFixed(1);
const xy=([x,y])=>[w/2-y*u,h/2-x*u],dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const docks=[[-13.04,4],[6,-8.04]];
function draw(d){
D=d;let station=['GOTO_STATION','DOCK','SERVICE','UNDOCK','STANDBY'].includes(d.state),cut=['MOW_PATCH','GOTO_PATCH'].includes(d.state);
let plan=(cut||d.state==='GOTO_STATION')?d.plan||[]:[],end=plan.at(-1),idx=d.station;
if(station&&end)idx=docks.findIndex(p=>dist(p,end)<.8);
if(station&&(idx==null||idx<0)&&d.bot)idx=docks.findIndex(p=>dist(p,d.bot)<2.3);
let aim=station?docks[idx]:cut?(end||d.patch):null;
let dest=station?['Charging station','Unloading station'][idx]:null;
let paused=d.age>3||!d.state;
put('live',(paused?'● WAITING FOR DATA (stale)':'● LIVE')+'   '+(d.sim==null?'':d.sim.toFixed(1)+' s'));
$('live').style.color=paused?'#ffba52':'#71efc7';
let idle=d.state==='PLAN'&&d.grass&&d.grass.length===0;
put('task',d.state==='SERVICE'&&dest?(d.eow?(idx===0?'End-of-work charging':'End-of-work unloading · emptying collection bin'):(idx===0?'Charging':'Emptying collection bin')):d.eow&&d.state==='GOTO_STATION'&&dest?(idx===0?'End-of-work charging · navigating':'End-of-work unloading · navigating'):idle?'Waiting for new mowing targets':names[d.state]||'Waiting for mission data');
put('code',d.state||'ROS 2 · DOMAIN 48');
put('goal',dest||(station?'Waiting for station data':cut?(end?'Nav2 goal · '+coord(end):d.patch?'Patch centre · '+coord(d.patch):'Waiting for path'):''));
put('detail',aim&&d.bot?'Straight-line distance '+dist(aim,d.bot).toFixed(1)+' m'+(station?' · to the pre-dock pose':''):d.state==='STRANDED'?'Check the charging, docking and undocking log entries.':d.state==='STANDBY'?'Docked at the charger · undocks automatically when new grass appears':'');
put('soc',pct(d.soc));put('bin',pct(d.bin));put('short',pct(d.short));put('pos',coord(d.bot));put('count',d.grass?.length??'—');
$('power').style.width=(d.soc||0)*100+'%';$('power').style.background=d.soc<.22?'#ff9567':'#60e6ab';$('fill').style.width=(d.bin||0)*100+'%';
put('blade',d.blade==null?'—':d.blade===0?'Off':d.blade.toFixed(0)+' rad/s');
put('bstat',d.bstat||'—');$('bstat').style.color=(d.bstat||'').startsWith('PAUSED')?'#ff9797':'';
put('guard',{OK:'Clear',SLOW_PERSON:'Slowing · person within 1.35 m',STOP_PERSON:'Stopped · person within 0.90 m',WAIT_CANDIDATES:'Stopped · detection data stale',REJECT_TWIST:'Invalid command rejected',IDLE:'No command',YIELD_PREDICT:'Yielding · predicted person path',STOP_PREDICT:'Stopped · predicted person path',ESCAPE:'Escaping · person approaching'}[d.guard]||d.guard||'—');
put('clear',d.clear==null?'No candidate':d.clear.toFixed(2)+' m');
put('target',d.target&&d.target.patch?('Patch ('+d.target.patch.join(', ')+') · '+coord([d.target.x,d.target.y])+' · remaining '+(d.target.remaining||[]).length):'—');
let k=d.dock||{};put('dockid',k.station!=null||k.marker_id!=null?(({charger:'Charger',unloader:'Unloader'})[k.station]||'—')+' · ID '+(k.marker_id??'—'):'—');
put('dockerr',k.d!=null?(k.d*100).toFixed(1)+' cm / '+(k.lat*100).toFixed(1)+' cm / '+k.head.toFixed(3)+' rad':'—');
put('dockres',k.phase?k.phase+(k.result?' · '+k.result:''):'—');
let v=d.vsync;put('vsync',v?(v.synced+'/'+v.tiles+' tiles synchronised · in flight '+v.inflight+' · failed '+v.failed+' · timeouts '+v.timeouts+' · mean '+v.lat_mean_ms+' ms'):'—');
$('vsync').style.color=v&&v.synced<v.tiles-5?'#ffba52':'';
$('mevents').replaceChildren(...((d.mevents||[]).length?d.mevents:['None']).map(t=>{let l=document.createElement('div');l.textContent=t;return l}));
put('near',!('near'in d)?'—':d.near==null?'Not detected':d.near.toFixed(2)+' m');
$('near').style.color=d.near!=null&&d.near<=1.65?'#ff9797':'';
$('events').replaceChildren(...(d.events||[]).map(([t,v])=>{let l=document.createElement('div');l.textContent=t+' s  ·  '+(names[v]||v);return l}));
w=c.clientWidth;h=c.clientHeight;u=Math.min((w-10)/20,(h-10)/30);
let r=window.devicePixelRatio||1;c.width=w*r;c.height=h*r;g.scale(r,r);
function box(p,a,b,col,stroke=false){let [x,y]=xy(p);g.fillStyle=g.strokeStyle=col;g.lineWidth=2;g[stroke?'strokeRect':'fillRect'](x-b*u/2,y-a*u/2,b*u,a*u)}
function circle(p,s,col,outline=false){g.beginPath();g.arc(...xy(p),s,0,7);g.fillStyle=g.strokeStyle=col;g.lineWidth=2;outline?g.stroke():g.fill()}
function line(ps,col,size,dash=[]){g.beginPath();ps.forEach(p=>g.lineTo(...xy(p)));g.setLineDash(dash);g.strokeStyle=col;g.lineWidth=size;g.stroke();g.setLineDash([])}
function tag(p,t,col){let [x,y]=xy(p);g.font='bold 12px system-ui';g.textAlign='center';g.textBaseline='middle';let a=g.measureText(t).width+10;x=Math.max(a/2,Math.min(w-a/2,x));y=Math.max(11,Math.min(h-11,y));g.fillStyle='#101e2e';g.fillRect(x-a/2,y-10,a,20);g.fillStyle=col;g.fillText(t,x,y)}
box([0,0],30,20,'#344651');
if(d.grid){let [n,s,x,y,z]=d.grid;z.forEach((v,i)=>{if(v<0)return;let a=x+(i%n+.5)*s,b=y+(Math.floor(i/n)+.5)*s;box([a,b],s+.025,s+.025,v>=54?'hsl('+(44-(v-54)*.36)+' 79% 49%)':'hsl('+(161-v*.56)+' 48% '+(24+v*.31)+'%)')})}
if(d.cuts&&d.grid){let [n,s,x,y]=d.grid;d.cuts.forEach((v,i)=>{if(v>0&&d.grid[4][i]<54)box([x+(i%n+.5)*s,y+(Math.floor(i/n)+.5)*s],s*.86,s*.86,'#61ffed')})}
for(let i=0;i<16;i++)line([[-15+2*i,-10],[-15+2*i,10]],'#0e1b244f',1);
for(let i=0;i<11;i++)line([[-15,-10+2*i],[15,-10+2*i]],'#0e1b244f',1);
for(let p of [[-6,5],[4,6.5],[9,-3],[-3,-5.5],[11,6],[-10,-4]]){circle(p,.53*u,'#132530');circle(p,.3*u,'#90a6a4')}
for(let [x,y,a,b] of [[0,8.9,2,.6],[-2,-8.9,2,.6],[2,0,3,1.5],[13,8,2.5,2.5],[7.4,-9.4,1,.9]])box([x,y],a,b,'#182731');
for(let p of d.grass||[])box(p,1.91,1.91,'#ffce67',true);
line(d.trail||[],'#d8ffecad',1.6,[3,4]);
if(cut&&$('order').checked)(d.route||[]).forEach((p,i)=>{if(d.grass?.some(q=>dist(p,q)<.05))tag([p[0]+.65,p[1]+.63],''+(i+1),'white')});
if(cut&&d.patch)box(d.patch,2,2,'#fff',true);
line(plan,'#0d263b',6);line(plan,'#64dcff',3);
tag([-14.35,4],'CHARGER','#ffe85c');tag([6,-9],'UNLOADER','#ffbf91');
for(let p of d.people||[]){circle(p,7,'#671d32');circle(p,5,'#ff7782')}
if(aim){circle(aim,11,'#062637',true);circle(aim,9,'#70edff',true);circle(aim,3,'white')}
if(d.bot){circle(d.bot,12,'#071522');g.save();g.translate(...xy(d.bot));g.rotate(-d.bot[2]);g.fillStyle='#ffea47';g.beginPath();g.moveTo(0,-11);g.lineTo(8,8);g.lineTo(0,5);g.lineTo(-8,8);g.fill();g.restore()}
if(!d.grid)tag([0,0],'Waiting for grass data…','#fff');
}
c.onmousemove=e=>{if(!D.grid)return;let [n,s,a,b,z]=D.grid,x=(h/2-e.offsetY)/u,y=(w/2-e.offsetX)/u;
if(Math.abs(x)>=15||Math.abs(y)>=10)return;
let v=z[Math.floor((x-a)/s)+n*Math.floor((y-b)/s)],p=D.grass?.find(p=>Math.abs(p[0]-x)<1&&Math.abs(p[1]-y)<1);
put('hint',coord([x,y])+'  ·  '+(v<0?'No grass':'Cell ≈ '+(v*.15).toFixed(1)+' cm')+(p?'  ·  Patch '+p[2]+' cm':''))};
setInterval(()=>{if($('cam').open && !document.hidden) $('photo').src='/camera.jpg?t='+Date.now()},500);
async function tick(){try{draw(await(await fetch('/live')).json())}catch(e){put('live','CONNECTION LOST');console.error(e)}setTimeout(tick,400)}tick()
</script></html>
'''
now=time.monotonic
data={}
seen={}
frame=(0,b"")
requested=-100.0
def put(k,v):
    seen[k]=now()
    data[k]=v
def snapshot():
    t=now()
    out={k:v for k,v in data.copy().items() if k in ('route','patch','station','events','sim','trail','dock','mevents','target','eow') or t-seen.get(k,0)<4}
    out['age']=round(t-seen.get('sim',0),1)
    return json.dumps(out,allow_nan=False).encode()
def xy(p):
    return [round(p.x,3),round(p.y,3)]
def parse(line):
    line=re.sub(r'\x1b\[[0-9;]*m','',line)
    if 'new route:' in line:
        ids=re.findall(r'\((?:np.int\d+\()?(\d+)\)?,\s*(?:np.int\d+\()?(\d+)\)?\)',line.split('new route:')[-1])
        if ids: put('route',[[-14+2*int(i),-9+2*int(j)] for i,j in ids])
    if '-> [' not in line: return
    if '[GOTO_STATION]' in line:
        if 'battery low' in line or 'not enough energy' in line: put('station',0)
        if 'bin full' in line: put('station',1)
        if 'end-of-work charging' in line: put('station',0);put('eow',True)
        if 'end-of-work unloading' in line: put('station',1);put('eow',True)
    if '-> [DOCK] charger' in line or '-> [SERVICE] charging' in line: put('station',0)
    if '-> [DOCK] unloader' in line or '-> [SERVICE] unloading' in line: put('station',1)
    a=re.search(r'\] patch \((?:np.int\d+\()?(\d+)\)?,\s*(?:np.int\d+\()?(\d+)',line)
    if a: put('patch',[-14+2*int(a[1]),-9+2*int(a[2])])
    if '-> [STANDBY]' in line: put('station',0)
    if '-> [PLAN]' in line: put('station',None);put('patch',None);put('eow',False)
def ros():
    import rclpy,tf2_ros
    from rclpy.qos import qos_profile_sensor_data as q
    from sensor_msgs.msg import BatteryState, Image
    import cv2,numpy as np
    from rosgraph_msgs.msg import Clock
    from geometry_msgs.msg import PoseArray
    from nav_msgs.msg import OccupancyGrid, Path as Route
    from std_msgs.msg import String,Float32,Float64
    from rcl_interfaces.msg import Log
    from tf2_ros import TransformException
    rclpy.init()
    n=rclpy.create_node('me48b_field_panel',enable_rosout=False)
    buf=tf2_ros.Buffer()
    listener=tf2_ros.TransformListener(buf,n)
    def sub(topic,typ,key,fun):
        n.create_subscription(typ,'/'+topic,lambda m:put(key,fun(m)),q)
    def camera(m):
        global frame
        t=now()
        if t-requested>2 or t-frame[0]<.33:return
        enc=m.encoding.lower()
        ch={'rgb8':3,'bgr8':3,'mono8':1,'rgba8':4,'bgra8':4}.get(enc)
        if not ch or not m.width or not m.height or m.step<m.width*ch or len(m.data)!=m.height*m.step:return
        a=np.frombuffer(m.data,dtype=np.uint8).reshape(m.height,m.step)[:,:m.width*ch].reshape(m.height,m.width,ch)
        if enc.startswith('rgb'):a=a[:,:,:3][:,:,::-1]
        if m.width>480:a=cv2.resize(a,(480,max(1,int(m.height*480/m.width))))
        ok,b=cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,78])
        if ok:frame=(t,b.tobytes())
    n.create_subscription(Image,'/camera/image_raw',camera,q)
    def clock(m):
        s=m.clock.sec+m.clock.nanosec*1e-9
        if s<data.get('sim',0)-1:
            data.clear();buf.clear()
        if s!=data.get('sim'):put('sim',s)
    n.create_subscription(Clock,'/clock',clock,q)
    def state(m):
        if m.data!=data.get('state'):
            put('events',([[int(data.get('sim',0)),m.data]]+data.get('events',[]))[:4])
        put('state',m.data)
    n.create_subscription(String,'/mission/state',state,q)
    n.create_subscription(Log,'/rosout',lambda m:parse(m.msg) if 'mission_manager' in m.name else None,q)
    sub('battery_state',BatteryState,'soc',lambda m:m.percentage if math.isfinite(m.percentage) else None)
    sub('bin_level',Float32,'bin',lambda m:m.data)
    sub('blade/status',String,'bstat',lambda m:m.data)
    sub('drive_guard/status',String,'guard',lambda m:m.data)
    sub('people/footprint_clearance',Float32,'clear',lambda m:m.data if math.isfinite(m.data) else None)
    sub('dock/status',String,'dock',lambda m:{**data.get('dock',{}),'result':None,**json.loads(m.data)})
    sub('grass/visual_status',String,'vsync',lambda m:json.loads(m.data))
    sub('mission/target',String,'target',lambda m:json.loads(m.data))
    n.create_subscription(String,'/mission/event',lambda m:put('mevents',([m.data]+data.get('mevents',[]))[:5]),10)
    sub('blade_cmd',Float64,'blade',lambda m:m.data)
    sub('grass/mowed_fraction',Float32,'short',lambda m:m.data)
    sub('people/nearest_distance',Float32,'near',lambda m:m.data if math.isfinite(m.data) else None)
    sub('people/detections',PoseArray,'people',lambda m:[xy(p.position) for p in m.poses])
    sub('grass/overgrown',PoseArray,'grass',lambda m:[xy(p.position)+[round(p.position.z*100,1)] for p in m.poses])
    sub('grass/recent_cuts',OccupancyGrid,'cuts',lambda m:list(m.data))
    sub('grass/height_grid',OccupancyGrid,'grid',lambda m:[m.info.width,m.info.resolution,*xy(m.info.origin.position),list(m.data)])
    sub('mission/route',Route,'route',lambda m:[xy(p.pose.position) for p in m.poses[1:]])
    sub('plan',Route,'plan',lambda m:[xy(p.pose.position) for p in m.poses] if m.header.frame_id=='map' else [])
    def pose():
        try: tr=buf.lookup_transform('map','base_footprint',rclpy.time.Time())
        except TransformException: return
        if abs(data.get('sim',0)-(tr.header.stamp.sec+tr.header.stamp.nanosec*1e-9))>3: return
        r=tr.transform.rotation
        p=xy(tr.transform.translation)
        put('bot',p+[math.atan2(2*(r.w*r.z+r.x*r.y),1-2*(r.z*r.z+r.y*r.y))])
        trail=data.get('trail',[])
        if not trail or math.dist(p,trail[-1])>.12:put('trail',(trail+[p])[-400:])
    n.create_timer(.15,pose)
    root=Path.cwd()/'results'
    files=[p for pat in ("normal_*.log","charge_*.log","unload_*.log","seated_*.log","crossing_*.log","service_*.log") for p in root.glob(pat)]
    if files:
        f=max(files,key=lambda p:p.stat().st_mtime)
        with f.open('rb') as log:
            log.seek(max(0,f.stat().st_size-2000000))
            for line in log.read().decode(errors='ignore').splitlines():parse(line)
    return n,listener
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        global requested
        if self.path.split('?')[0]=='/camera.jpg':
            requested=now()
            ts,body=frame
            if not body or requested-ts>2:return self.send_error(503)
            self.send_response(200)
            self.send_header('Content-Type','image/jpeg')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path not in ('/','/live'):return self.send_error(404)
        page=self.path=='/'
        body=HTML.encode() if page else snapshot()
        self.send_response(200)
        self.send_header('Content-Type',('text/html' if page else 'application/json')+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
if __name__=='__main__':
    node,listener=ros()
    import rclpy
    try: server=ThreadingHTTPServer(('127.0.0.1',8748),Handler)
    except OSError: server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url='http://127.0.0.1:%d/'%server.server_port
    print('ME48B  |  '+url+'   •   Ctrl+C: close the dashboard',flush=True)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    if not os.environ.get('MOWER_NO_BROWSER'): threading.Thread(target=webbrowser.open,args=(url,),daemon=True).start()
    try:rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        server.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
PY
