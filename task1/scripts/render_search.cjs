/* Offline. Inputs from tests/mission_gazebo.py --video --order 312 --target banana.
   node scripts/render_search.cjs logs/NAME/run_01 logs/NAME/search.mp4 [--preview]
   Requires playwright, Chromium and ffmpeg. Set PLAYWRIGHT_PATH, CHROME or FFMPEG if needed. */
const fs=require('node:fs'),path=require('node:path');
const {spawn}=require('node:child_process'),{once}=require('node:events');
const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright');
const [run,out,flag]=process.argv.slice(2),preview=flag==='--preview',fps=20;
if(!out||!out.endsWith('.mp4')||(flag&&!preview))throw Error('Supply a SIM run directory and a new .mp4 file');
const prefix=out.slice(0,-4);
if(!preview&&(fs.existsSync(out)||fs.existsSync(prefix+'.json')))throw Error('Use a fresh filename');
function encoder(){
  const win = process.platform==='win32' && !process.env.FFMPEG;
  const dest = win ? path.resolve(out).replace(/^([A-Za-z]):/,(_,drive)=>'/mnt/'+drive.toLowerCase()).replaceAll('\\','/') : out;
  return spawn(win?'wsl.exe':process.env.FFMPEG||'ffmpeg',[
    ...(win?['-d','Ubuntu-22.04','--exec','ffmpeg']:[]),'-hide_banner','-loglevel','error','-n','-f','image2pipe',
    '-framerate',String(fps),'-vcodec','mjpeg','-i','pipe:0','-an','-pix_fmt','yuv420p','-c:v','libx264','-threads','4',
    '-crf','17','-movflags','+faststart','-metadata','title=COMP0182 | Three doors, one target (Gazebo simulation)',dest
  ],{stdio:['pipe','ignore','inherit'],windowsHide:true});
}
const opts={headless:true,args:['--disable-background-networking']};
if(process.env.CHROME)opts.executablePath=process.env.CHROME;
else if(process.platform==='win32') opts.executablePath='C:/Program Files/Google/Chrome/Application/chrome.exe';

const get=rel=>JSON.parse(fs.readFileSync(path.resolve(run,rel),'utf8'));
const arena=get(path.resolve(__dirname,'../config/static/arena.json'));
const v=get('verification.json'),scene=get('scenario.json');
const mission=path.basename(v.evidence);
if(!v.success||!/^SIM_[0-9_]+\.json$/.test(mission))throw Error('Need a verified SIM mission');
const e=get('logs/missions/'+mission);
if(e.mode!=='SIM'||!e.success||e.chosen!==v.expected_room||e.target!==scene.target||e.signs.length!==3||
   e.arrivals.length!==4||!e.video_origin_monotonic||!e.track.length||e.signs.some((s,i)=>s.marker_id!==v.expected_ids[i]||
    s.room!=='room_'+(i+1)||s.image_stamps_ns.length<3))throw Error('No complete synchronized mission');
const frames=fs.readFileSync(path.join(run,'camera/frames.csv'),'utf8').trim().split(/\r?\n/).slice(1)
  .map(line=>{let [ns,mono,file]=line.split(',');if(!/^\d{18}\.jpg$/.test(file)||Number(file.slice(0,-4))!==Number(ns))throw Error('Bad image row');
      return{ns:Number(ns),t:Number(mono)-e.video_origin_monotonic,file}});
const byStamp=new Map(frames.map((r,i)=>[r.ns,i])),readings=e.signs.map(s=>s.image_stamps_ns.map(t=>byStamp.get(t)));
if(readings.some(seq=>seq.some(v=>v===undefined)))throw Error('One of the decision images is missing from the recording');
const active=frames.filter(f=>f.t>=0&&f.t<=e.duration_s);
const missing=Math.max(active[0].t,...active.slice(1).map((f,i)=>f.t-active[i].t),e.duration_s-active.at(-1).t);
if(missing>.45||frames.some((f,i)=>i&&(f.ns<=frames[i-1].ns||f.t<=frames[i-1].t)))throw Error('Stale, missing or reordered frames');
const speed=4,scenes=[];
function clip(from,to,hold=0,at=-1){
   const n=Math.round((hold||(to-from)/speed)*fps);
   for(let i=0;i<n;i++)scenes.push({time:from+(to-from)*i/n,at});
}
let t=0;
clip(0,0,2.4,-2);
for(let j=0;j<3;j++){const b=e.signs[j].t_s;clip(t,b);clip(b,b,2.25,j);t=b}
clip(t,e.duration_s);clip(e.duration_s,e.duration_s,3,3);
async function runFilm(){
 const browser=await chromium.launch(opts);
 let proc,finish;
 try{
  const p=await browser.newPage({viewport:{width:1280,height:720}});
  await p.route('**/*',r=>r.abort());
  await p.evaluate(({e,arena,speed})=>{
    const canvas=document.createElement('canvas');canvas.width=1280;canvas.height=720;
    const g=canvas.getContext('2d',{alpha:false});
    const navy='#102e40',ink='#142f42',blue='#1667ab',teal='#03776d',pale='#e9f2f3',white='#ffffff',
          mint='#64e4c5',orange='#ffae6e',muted='#4b6777';
    const cn={apple:'苹果',strawberry:'草莓',banana:'香蕉'},target=cn[e.target]||e.target;
    function rect(x,y,w,h,color,r=0){g.fillStyle=color;g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}
    function text(s,x,y,n=20,color=ink,bold=500,align='left'){
       g.fillStyle=color;g.font=bold+' '+n+'px "Microsoft YaHei UI","Noto Sans CJK SC","Arial",sans-serif';
       g.textAlign=align;g.fillText(s,x,y)
    }
    function circle(x,y,r,color){g.fillStyle=color;g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fill()}
    const ang=arena.world_from_arena.yaw_rad,[dx,dy]=arena.world_from_arena.translation_m;
    const scale=54,ox=808,oy=466;
    function map(x,y){
       x-=dx;y-=dy;
       return [ox+(x*Math.cos(ang)+y*Math.sin(ang))*scale,oy-(y*Math.cos(ang)-x*Math.sin(ang))*scale];
    }
    let pic;
    window.draw=async({time,at,img,ns})=>{
       if(img){pic=new Image();pic.src='data:image/jpeg;base64,'+img;await pic.decode()}
       rect(0,0,1280,720,pale);
       const read=e.signs.filter(s=>s.t_s<=time+.000001),j=read.length,done=at===3,freeze=at>=0&&at<3;
       rect(0,0,1280,90,navy);
       text('01   /   单车找水果',34,55,24,mint,700);
       text('目标　'+target,345,55,27,white,700);
       text('GAZEBO   /   仿真',1242,39,19,white,600,'right');
       text(at===-1?'回放 ×'+speed+'   ·   任务 '+time.toFixed(1)+' s':(freeze?'读牌定格   ·   第 3 帧':done?'停车定格   ·   '+time.toFixed(1)+' s':'演示导览'),1242,68,17,mint,500,'right');
       rect(26,105,668,503,white,12);
       g.drawImage(pic,40,116,640,480);
       rect(49,124,223,31,navy,6);
       text('前置相机  /  '+(ns/1e9).toFixed(3)+' s',61,146,17,white,600);
       rect(712,105,542,503,white,12);
       text('定位轨迹',737,139,20,ink,700);text('TF 估计  /  门牌按读数揭晓',1233,138,15,muted,500,'right');
       for(const {bounds_m:[xa,ya,xb,yb]} of arena.walls)
         rect(ox+xa*scale,oy-yb*scale,(xb-xa)*scale,(yb-ya)*scale,'#b5cbd1');
       for(let k=0;k<3;k++){
         const a=e.arrivals[k].requested,[x,y]=map(a[0],a[1]);
         const known=k<j,hit=known&&read[k].label===e.target;
         circle(x,y,6,known?teal:'#9cb1b8');text('B'+(k+1),x,y+25,13,ink,700,'center');
         rect(x-30,174,60,41,hit?'#ffe6cd':known?'#d7f1e9':pale,6);
         text(known?cn[read[k].label]:'?',x,201,17,hit?'#963f10':known?teal:muted,700,'center');
       }
       let tracks=e.track.filter(r=>r[0]<=time);if(!tracks.length)tracks=[e.track[0]];
       g.lineJoin='round';g.lineCap='round';g.strokeStyle=blue;g.lineWidth=3.4;g.beginPath();
       for(const [i,q] of tracks.entries()){const [xx,yy]=map(q[1],q[2]);if(i)g.lineTo(xx,yy);else g.moveTo(xx,yy)}
       g.stroke();const [,xx,yy,yaw]=tracks.at(-1),[tx,ty]=map(xx,yy);circle(tx,ty,12,white);circle(tx,ty,10,blue);
       g.save();g.translate(tx,ty);g.rotate(ang-yaw);g.fillStyle=white;g.beginPath();g.moveTo(7,0);g.lineTo(-4,-5);g.lineTo(-4,5);g.fill();g.restore();
       for(let k=0;k<3;k++){
         const x=728+k*170,known=k<j,match=known&&read[k].label===e.target;
         rect(x,483,164,109,match?'#ffeedc':known?'#e3f5ee':'#edf3f5',8);
         text('0'+(k+1)+'  /  房间 '+(k+1),x+13,506,14,muted,600);
         text(known?cn[read[k].label]+'   ID '+read[k].marker_id:'未确认',x+13,540,19,match?'#993e10':known?teal:muted,700);
         text(known?'3 帧一致   '+read[k].t_s.toFixed(1)+' s':'等待停车读牌',x+13,570,14,muted,500);
       }
       rect(0,623,1280,97,navy);
       let caption='先到一号门口。只有停稳后收到的新画面才会计入判断。';
       if(j){
         const p=read[j-1],found=read.some(a=>a.label===e.target);
         if(j===3)caption='三块牌都读完了。唯一的'+target+'在 '+e.chosen.slice(-1)+' 号房，前往房内停车点。';
         else if(found)caption='已经找到'+target+'，仍要读完其余门牌，确认目标只有一个。';
         else caption='第 '+j+' 块牌是'+cn[p.label]+'，继续前往下一扇门。'
       }
       if(done)caption='任务完成。四次到位检查通过，最后停在 '+e.chosen.slice(-1)+' 号房。';
       if(at===-2)caption='三扇门，一次选择。牌序已打乱，小车能找到'+target+'吗？';
       text(caption,35,665,25,white,700);
       text('相机显示源图像的仿真时间，任务按电脑经过时间计时。定格取该次确认的最后一帧。',35,695,16,'#b7d3df');
       text(j+' / 3',1233,675,33,mint,700,'right');
       rect(0,714,1280*time/e.duration_s,6,mint);
       return canvas.toDataURL('image/jpeg',.94).split(',')[1]
    }
  },{e,arena,speed});
  if(!preview){proc=encoder();finish=once(proc,'exit');proc.stdin.on('error',()=>{})}
  const checks=[-2,0,1,2,3].map(part=>scenes.findIndex(s=>s.at===part)).concat([110,260,410]);
  let next=0,last=-1;
  for(let i=0;i<scenes.length;i++){
    if(preview&&!checks.includes(i))continue;
    const {time,at}=scenes[i];
    while(next+1<frames.length && frames[next+1].t<=time)next++;
    const k=(at>=0&&at<3)?readings[at].at(-1):next;
    const img=k===last?undefined:fs.readFileSync(path.join(run,'camera',frames[k].file),'base64');
    last=k;
    const b=Buffer.from(await p.evaluate(o=>window.draw(o),{time,at,img,ns:frames[k].ns}),'base64');
    if(preview){fs.writeFileSync(prefix+'-'+String(i).padStart(4,'0')+'.jpg',b);continue}
    if(proc.exitCode!==null)throw Error('ffmpeg stopped');
    await new Promise((yes,no)=>proc.stdin.write(b,e=>e?no(e):yes()));
  }
  if(proc){
    proc.stdin.end();const [code]=await finish;if(code!==0)throw Error('ffmpeg failed');
    fs.writeFileSync(prefix+'.json',JSON.stringify({simulation:true,mission,frames:scenes.length,
        fps,speed,wall_s:e.duration_s,camera_frames:active.length,maximum_receipt_gap_s:missing,
        decisions:e.signs.map(r=>r.image_stamps_ns),room:e.chosen},null,2)+'\n',{flag:'wx'})
  }
  console.log({frames:scenes.length,seconds:scenes.length/fps,missing,room:e.chosen})
 }finally{if(proc&&!proc.stdin.writableEnded)proc.stdin.end();await browser.close()}
}
runFilm().catch(e=>{console.error(e);process.exitCode=1});
