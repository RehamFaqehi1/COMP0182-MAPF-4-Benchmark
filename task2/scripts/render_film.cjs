/* Render a local, silent SIM explainer from two audited HTML replays.
   node scripts/render_film.cjs results/showcase/index.html results/film_slow/review/index.html results/film_slow results/showcase/swap.mp4 [--preview]
   node scripts/render_film.cjs --gate results/gate_review/index.html results/gate_review/release.mp4 [--preview]
   Requires playwright, Chrome/Chromium and ffmpeg. Override PLAYWRIGHT_PATH, CHROME, FFMPEG.
   Reuses the same canvas functions as the offline replay. Input must be our own generated file.
   No network, velocity publisher, Gazebo or robot connection. */
const fs = require('node:fs'), path = require('node:path'), {pathToFileURL} = require('node:url');
const {spawn} = require('node:child_process'), {once} = require('node:events');
const {chromium} = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const gateMode=process.argv[2]==='--gate';
const [review, one, filming, out, flag] = gateMode ?
    [process.argv[3],null,null,process.argv[4],process.argv[5]] : process.argv.slice(2);
const preview = flag === '--preview', fps = 20;
if(!out || !out.endsWith('.mp4') || (flag && !preview)) throw Error('Supply two index.html paths, filming directory and new .mp4');
const prefix=out.slice(0,-4);
if(!preview && (fs.existsSync(out) || fs.existsSync(prefix+'.json'))) throw Error('Use a fresh name');
function encoder(){
  const win = process.platform==='win32' && !process.env.FFMPEG;
  const dest = win ? path.resolve(out).replace(/^([A-Za-z]):/,(_,drive)=>'/mnt/'+drive.toLowerCase()).replaceAll('\\','/') : out;
  return spawn(win?'wsl.exe':process.env.FFMPEG||'ffmpeg',[
    ...(win?['-d','Ubuntu-22.04','--exec','ffmpeg']:[]),'-hide_banner','-loglevel','error','-n','-f','image2pipe',
    '-framerate',String(fps),'-vcodec','mjpeg','-i','pipe:0','-an','-pix_fmt','yuv420p','-c:v','libx264','-threads','4',
    '-crf','17','-movflags','+faststart','-metadata','title=COMP0182 | Two robots, one passage (Gazebo simulation)',dest
  ],{stdio:['pipe','ignore','inherit'],windowsHide:true});
}
const cam=gateMode?null:JSON.parse(fs.readFileSync(path.join(filming,'camera.json'),'utf8'));
const filmed=gateMode?null:JSON.parse(fs.readFileSync(one,'utf8').split('\n').find(s=>s.startsWith('const data=')).slice(11,-1));
const capture=gateMode?null:filmed.runs.find(x=>x.row.run===path.basename(path.resolve(filming)));
if(!gateMode&&(!capture || !capture.row.success || capture.row.source!=='gazebo'||Math.abs(cam.duration_s-capture.row.duration_s)>.01||
    cam.max_gap_s>.5||capture.row.delay_s!==24||!capture.row.release_s||capture.row.strategy!=='rolling'))
  throw Error('Need a complete, timestamped delayed rolling recording');
const frames=gateMode?[]:fs.readdirSync(path.join(filming,'frames')).filter(s=>/^\d+\.jpg$/.test(s)).sort()
 .map(name=>({name,s:(Number(name.slice(0,-4))-cam.sim_origin_ns)/1e9}));
if(!gateMode&&frames.filter(f=>f.s>=0&&f.s<=cam.duration_s).length!==cam.frames)throw Error('Missing original frames');
const opts={headless:true,args:['--disable-background-networking']};
if(process.env.CHROME)opts.executablePath=process.env.CHROME;
else if(process.platform==='win32') opts.executablePath='C:/Program Files/Google/Chrome/Application/chrome.exe';
async function compose(){
 const browser=await chromium.launch(opts);
 let proc, finish;
 try{
  const page=await browser.newPage({viewport:{width:1280,height:720}});
  await page.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort());
  await page.goto(pathToFileURL(path.resolve(review)).href);
  const info=await page.evaluate(({film,cam})=>{
   const pair=[pick('cbs'),pick('rolling')];
   const losses=['wifi','blackout'].map(f=>selectable.find(q=>q.row.expected && q.row.fault===f));
   if(pair.some(q=>!q||!q.row.success)||losses.some(q=>!q)||mode!=='SIM'||[film,...pair,...losses].some(q=>q.row.map_sha256!==scene.checksum||q.row.source!=='gazebo'))throw Error('Missing comparison, map or deliberate faults');
   const longest=list=>Math.max(...list.map(q=>q.row.duration_s));
   const scale=[7,1.5,.70], lengths=[longest(pair),film.row.duration_s,longest(losses)];
   const duration=[3.8,...lengths.map((t,i)=>t/scale[i]+2.0),4.5];
   const starts=duration.map((_,i)=>duration.slice(0,i).reduce((a,b)=>a+b,0));
   const cvs=document.createElement('canvas');cvs.width=1280;cvs.height=720;
   const g=cvs.getContext('2d',{alpha:false});
   const white='#ffffff',navy='#102e40',mint='#5ce1c1',muted='#aac5cf',amber='#ffa364',bg='#eaf1f2';
   const label=(s,x,y,n=20,color=ink,align='left',weight=500,mono=false)=>txt(g,s,x,y,n,color,align,weight,mono);
   function rect(x,y,w,h,c,r=0){g.fillStyle=c;g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}
   function head(part,title,detail){
    rect(0,0,1280,720,bg);rect(0,0,1280,95,navy);
    label('0'+part+' / 03',40,27,17,mint,'left',700,true);
    label('COMP0182   /   双车换位',143,27,16,muted);
    label(title,39,64,28,white,'left',700);
    label('GAZEBO   ·   SIM',1240,27,17,mint,'right',700,true);
    label(detail,1240,65,19,white,'right',500)
   }
   function foot(a,b,t,end){
    rect(0,624,1280,96,navy);label(a,40,651,23,white,'left',700);
    label(b,40,690,17,muted);
    line(g,0,716,1280*Math.min(t/end,1),716,mint,7)
   }
   function board(q,x,t,bounds,cap,story,subtitle,color){
    const r=q.row,et=Math.min(r.duration_s,t),hit=sample(q,et),[a,note,b]=state(q,et);
    rect(x,112,592,495,white,13);rect(x+18,133,6,42,color,3);
    label(story,x+38,143,23,ink,'left',700);label(subtitle,x+38,170,15,gray);
    label(fmt(et)+' s',x+571,147,28,ink,'right',700,true);
    label(r.run.split('/')[1]||r.run,x+571,173,13,gray,'right',500,true);
    g.save();g.translate(x+16,191);arena(g,560,262,q,et,bounds);g.restore();
    label('A  '+a,x+22,479,17,colors[0],'left',700);
    label(note,x+296,479,17,ink,'center',700);label('B  '+b,x+570,479,17,colors[1],'right',700);
    line(g,x+16,500,x+576,500,'#e1eaeb',1);
    g.save();g.translate(x+7,507);graph(g,401,92,q,et,cap,4);g.restore();
    label('当前中心距',x+504,528,15,gray,'center');
    label(fmt(hit?.[5],3)+' m',x+504,555,22,ink,'center',700,true);
    label('最近 '+fmt(r.min_m,3)+' m',x+504,583,14,gray,'center')
   }
   function intro(last){
    rect(0,0,1280,720,navy);
    const p=pair[1],bounds=rangeFor(p),s=184,ox=640-(bounds[0]+bounds[2])/2*s,oy=445+(bounds[1]+bounds[3])/2*s;
    label('COMP0182  /  MULTI-ROBOT PATH FINDING',64,64,18,mint,'left',700,true);
    label('GAZEBO   /   仿真记录',1216,64,17,muted,'right');
    line(g,64,100,1216,100,'#315163');
    label(last?'什么时候走，取决于对方走到哪儿。':'两台车，一条通道',62,166,49,white,'left',700);
    label(last?'真车还需复测用时、最近中心距、成功率，并留存现场录像。':'互换起终点。如果另一台车迟到了，什么时候可以先走？',65,236,26,muted);
    for(let i=0;i<2;i++){
     let pts=p.track.map(r=>[ox+r[1+2*i]*s,oy-r[2+2*i]*s]);
     let c=i?amber:mint;
     g.strokeStyle=c;g.lineWidth=5;g.lineCap='round';g.beginPath();
     pts.forEach(([x,y],k)=>k?g.lineTo(x,y):g.moveTo(x,y));g.stroke();
     const [x,y]=pts[last?pts.length-1:0];circle(g,x,y,24,c,navy,5);label(i?'B':'A',x,y,23,navy,'center',700,true)
    }
    line(g,64,588,1216,588,'#315163');
    label(last?'完整试次、失败记录和轨迹可在同目录 index.html 中查看。':'01   同时出发                 02   B 车晚到                 03   里程计消息中断',64,639,21,white,'left',600);
    label('仿真轨迹  /  '+p.row.run,1216,683,14,muted,'right')
   }

   const shotXY=(p)=>[.5*cam.width+(p[0]-(film.track[0][1]+film.track[0][3])/2)*cam.width/cam.span_m,
     .5*cam.rows-(p[1]-(film.track[0][2]+film.track[0][4])/2)*cam.width/cam.span_m];
   let lastImg=null;
   async function movie(t,picture,stamp){
    head(2,'B 车晚 24 秒，A 车该等在哪儿？','仿真相机俯拍   /   1.5 倍速');
    if(picture){
     const img=new Image();img.src='data:image/jpeg;base64,'+picture;await img.decode();lastImg=img
    }
    if(!lastImg)throw Error('Missing first film frame');
    const et=Math.min(stamp,film.row.duration_s),[a,note,b]=state(film,et),row=sample(film,et),i=idx(film.track,et);
    rect(35,118,860,481,navy,11);
    g.save();g.translate(40,122);g.scale(848/cam.width,848/cam.width);
    g.drawImage(lastImg,0,0);g.lineJoin='round';g.lineCap='round';
    for(let k=0;k<2;k++){
     const key=k?'B':'A',c=colors[k],off=1+2*k;
     const [bx,by]=shotXY(film.bays[key]);
     g.save();g.translate(bx,by);g.rotate(Math.PI/4);rect(-9,-9,18,18,'#ffffffe0',1);rect(-6,-6,12,12,c,1);g.restore();
     const plot=pts=>{g.beginPath();pts.forEach((p,j)=>{const [x,y]=shotXY(p);j?g.lineTo(x,y):g.moveTo(x,y)})};
     plot(film.plan[key]);g.setLineDash([9,10]);g.strokeStyle='#ffffffe0';g.lineWidth=3;g.stroke();g.setLineDash([]);
     if(i>=0){
      plot(film.track.slice(0,i+1).map(p=>p.slice(off,off+2)));
      g.strokeStyle='#fffc';g.lineWidth=9;g.stroke();g.strokeStyle=c;g.lineWidth=5;g.stroke()
     }
     if(row){
      const [x,y]=shotXY(row.slice(off,off+2));
      circle(g,x,y,37,null,'#ffffffe0',4);circle(g,x,y,37,null,c,2);
      const by=y+(k?62:-62);circle(g,x,by,18,c,white,2);label(key,x,by,21,white,'center',700,true)
     }
    }
    g.restore();
    rect(917,118,328,481,white,12);
    label('任务时间',941,149,17,gray);label(fmt(et)+' s',1221,152,32,navy,'right',700,true);
    rect(941,186,280,6,bg,3);rect(941,186,280*et/film.row.duration_s,6,colors[0],3);
    const items=[['A',a],['B',b]];
    items.forEach(([id,msg],k)=>{
     const y=232+k*49;circle(g,957,y,16,colors[k]);label(id,957,y,19,white,'center',700,true);
     label(msg,994,y,21,navy,'left',600)
    });
    line(g,941,318,1221,318,'#d7e5e5');label('当前中心距',941,349,17,gray);
    label(fmt(row?.[5],3)+' m',1221,349,23,navy,'right',700,true);
    const ev=[[0,'A 先出发'],[film.events.find(e=>e[1]==='A'&&e[2]==='wait')?.[0],'A 到让行点'],[24,'B 出发'],[film.row.release_s,'通道放行'],[film.row.duration_s,'双车到位']].filter(([v])=>v!=null);
    for(const [j,[s,description]] of ev.entries()){
     const y=399+j*40,color=s<=et+.02?colors[0]:gray;
     circle(g,948,y,5,s<=et+.02?colors[0]:white,color,1.5);
     label(fmt(s)+'s',966,y,16,color,'left',700,true);
     label(description,1052,y,17,color,'left',s<=et+.02?700:400)
    }
    let cap=et<24?'A 先走到侧面，给 B 留出进场路线。':et<film.row.release_s?
       'B 已出发。A 仍等在让行点，直到 B 驶过冲突区。':et<film.row.duration_s-.1?
       'B 已越过冲突区。A 出发，B 在行进中切换下一段。':
       '两车到位。这一轮最近中心距为 '+fmt(film.row.min_m,3)+' 米。';
    foot(cap,'白虚线为计划，彩线为 Gazebo 轨迹，菱形为让行点。单独录像试次，不计入性能统计。',et,film.row.duration_s)
   }
   window.drawFilm=async (seconds,part,picture,stamp)=>{
    if(part===0||part===4)intro(part===4);
    else{
     let t=(seconds-starts[part])*scale[part-1],end=lengths[part-1];t=Math.max(0,Math.min(end,t));
     if(part===2)await movie(t,picture,stamp);
     else if(part===1){
      head(1,'同一条走廊，两种换位方式','同一仿真时间轴   /   7 倍速');
      const bounds=union(...pair.map(rangeFor));
      board(pair[0],35,t,bounds,end,'逐格 CBS','每步都等两车确认，再走下一格。','#67748a');
      board(pair[1],653,t,bounds,end,'连续换段','走两段平滑路线，条件满足就切换。',colors[0]);
      const cap=t<lengths[0]*.25?'虚线为计划，实线为 Gazebo 轨迹。下方曲线是两车中心距。':
       t<end-.1?'右侧先完成，左侧仍在逐格确认。注意两辆车各自停了多少次。':
       '本组示例用时分别为 '+fmt(pair[0].row.duration_s)+' 秒和 '+fmt(pair[1].row.duration_s)+' 秒。';
      foot(cap,'各取常速成功试次中用时居中的一次。红线为 0.424 米中心距下限。路线和执行方式都有变化。',t,end)
     }else{
      head(3,'收到停车证据，才知道车停了','监督器输入测试   /   0.7 倍速');
      const bounds=union(...losses.map(rangeFor));
      board(losses[0],35,t,bounds,end,'模拟短时失联','B 车里程计消息中断 1.2 秒。','#b26c29');
      board(losses[1],653,t,bounds,end,'模拟持续失联','B 车里程计消息不再恢复。','#b45350');
      const cap=t<3?'两台车都在运动。第 3 秒，让监督器收不到 B 车的里程计。':
        t<end-.1?'位置或速度消息过期，两车都取消任务，等待新的静止反馈。':
        '左侧收到静止反馈。右侧只能标为“停车未确认”，现场必须核查。';
      foot(cap,'这里模拟消息缺失，未切断实际网络。上图是仿真观察器看到的位置，控制器不读取这些真值。',t,end)
     }
    }
    return cvs.toDataURL('image/jpeg',.94).split(',')[1];
   };
   return {duration,starts,scale,lengths,ids:[...pair,film,...losses].map(q=>q.row.run)};
  },{film:capture,cam});
  const total=info.duration.reduce((a,b)=>a+b,0),count=Math.ceil(total*fps);
  console.log(JSON.stringify(info),count,'frames');
  if(!preview){proc=encoder();finish=once(proc,'exit');proc.stdin.on('error',()=>{})}
  let prev=-1,k=0;
  const checks=[1.5,info.starts[1]+2.8,info.starts[1]+7,info.starts[2]+12,info.starts[2]+19,
    info.starts[2]+23.5,info.starts[3]+5.5,info.starts[4]-1,info.starts[4]+.9].map(s=>Math.round(s*fps));
  for(let i=0;i<count;i++){
   if(preview&&!checks.includes(i))continue;
   const seconds=i/fps,part=info.starts.findLastIndex(t=>t<=seconds);
   let picture,stamp;
   if(part===2){
    let et=Math.min(info.lengths[1],(seconds-info.starts[2])*info.scale[1]);
    while(k+1<frames.length&&frames[k+1].s<=et+1e-6)k++;
    if(et>=cam.duration_s&&frames[k+1])k+=Number(frames[k].s<et-.001);
    if(k!==prev)picture=fs.readFileSync(path.join(filming,'frames',frames[k].name),'base64');
    prev=k;stamp=Math.max(0,Math.min(cam.duration_s,frames[k].s));
   }
   const bytes=Buffer.from(await page.evaluate(args=>window.drawFilm(...args),[seconds,part,picture,stamp]),'base64');
   if(preview){fs.writeFileSync(prefix+'-'+String(i).padStart(4,'0')+'.jpg',bytes);continue}
   if(proc.exitCode!==null)throw Error('Encoder stopped');
   await new Promise((ok,err)=>proc.stdin.write(bytes,e=>e?err(e):ok()));
   if(i%200===0)console.log('Frame',i,'of',count)
  }
  if(proc){
   proc.stdin.end();
   const [exit]=await finish;
   if(exit!==0)throw Error('ffmpeg failed');
   fs.writeFileSync(prefix+'.json',JSON.stringify({...info,fps,frames:count,simulation:true},null,2)+'\n',{flag:'wx'})
  }
 }finally{if(proc&&!proc.stdin.writableEnded)proc.stdin.end();await browser.close()}
}

// A second cut for the release-window experiment. Both trials use the same
// schedule, start delay and dropout. The camera is a view of measured tracks.
async function gateFilm(){
 const browser=await chromium.launch(opts);
 let proc,finish;
 try{
  const page=await browser.newPage({viewport:{width:1280,height:720}});
  await page.route('**/*',r=>r.request().url().startsWith('file:')?r.continue():r.abort());
  await page.goto(pathToFileURL(path.resolve(review)).href);
  const info=await page.evaluate(partial=>{
   const pair=[false,true].map(check=>selectable.find(q=>q.row.fault==='wifi'&&q.row.trial_no===1&&q.row.confirm_release===check));
   if(mode!=='SIM'||pair.some(q=>!q||q.row.source!=='gazebo'||q.row.strategy!=='adaptive'||
       q.row.delay_s!==24||q.row.fault_at_s!==30.2||q.row.map_sha256!==scene.checksum||
       q.row.stop!=='stop_observed'||!q.row.expected))throw Error('Expected matched, observed SIM trials');
   const event=(q,k)=>q.events.find(e=>e[2]===k)?.[0];
   const [a,b]=pair, inj=event(a,'inject'), grant=event(a,'release'), end=event(a,'abort');
   if(inj!==event(b,'inject')||!a.row.exit_during_loss||b.row.exit_during_loss||!event(b,'propose')||
       event(b,'propose')>grant||!(inj<grant&&grant<end&&grant<event(b,'abort')))throw Error('Check event order');
   const stats=[false,true].map(check=>{
    const list=runs.map(q=>q.row).filter(r=>r.confirm_release===check&&r.strategy==='adaptive'&&r.delay_s===24&&r.cap===.25);
    const blocked=list.filter(r=>r.fault_at_s===30.2&&['wifi','blackout'].includes(r.fault));
    const eligible=blocked.filter(r=>r.exit_during_loss!=null);
    const clear=list.filter(r=>!r.fault);
    if(!partial&&(blocked.length!==6||clear.length!==3))throw Error('Need all declared attempts');
    const successes=clear.filter(r=>r.success);
    const waits=successes.map(r=>r.confirm_delay_s).filter(v=>v!=null).sort((x,y)=>x-y);
    const delay=waits.length?(waits[Math.floor(waits.length/2)]+waits[Math.floor((waits.length-1)/2)])/2:null;
    return {n:eligible.length,sent:eligible.filter(r=>r.exit_during_loss).length,attempts:blocked.length,
       completed:successes.length,controls:clear.length,delay};
   });
   const canvas=document.createElement('canvas');canvas.width=1280;canvas.height=720;
   const g=canvas.getContext('2d',{alpha:false}),navy='#102e40',white='#fff',pale='#edf3f4',mint='#62e7c8',warm='#ffaa60',dim='#a9c4cf';
   const text=(s,x,y,n=20,c=ink,align='left',w=600,m=false)=>txt(g,s,x,y,n,c,align,w,m);
   const box=(x,y,w,h,c,r=0)=>{g.fillStyle=c;g.beginPath();g.roundRect(x,y,w,h,r);g.fill()};
   const bounds=union(rangeFor(a),rangeFor(b)),start=inj-.4;
   const maxEnd=Math.max(...pair.map(q=>q.row.duration_s));
   const speed=.08,freeze=8+(grant-start)/speed, resume=freeze+2.7, after=resume+(end+.1-grant)/speed;
   const summary=after+4,total=summary+6.2;
   function intro(last){
    box(0,0,1280,720,navy);
    text('COMP0182    /    TWO ROBOTS, ONE PASSAGE',56,55,18,mint,'left',700,true);
    text('GAZEBO   /   SIM   ·   监督程序输入试验',1224,55,17,dim,'right');
    line(g,56,92,1224,92,'#34586c',1.5);
    if(!last){
     text('放行前的最后一条消息',55,175,55,white,'left',700);
     text('B 还在走，A 正等着出发。此刻收不到 B 的轮速，A 还该走吗？',59,259,28,dim);
     text(fmt(end-inj)+' s',53,399,110,warm,'left',700,true);
     text('从里程计开始断流，到程序请求取消。',62,502,25,white);
     text('同一条路线，两种决定。放慢这段时间看一遍。',62,555,24,dim);
     const ox=768,oy=422;
     for(let i=0;i<11;i++){
      const x=ox+i*41;
      line(g,x,oy-48,x,oy+48,i<4||i===10?mint:'#415967',i<4||i===10?7:2);
      if(i>3&&i<10)line(g,x-8,oy+8,x+8,oy-8,warm,2.3)
     }
     text('收到',ox+60,514,18,mint,'center');
     text('未收到',ox+265,514,18,warm,'center');
     text('消息示意',ox+206,569,15,dim,'center');
    }else{
     text('这段空档里，谁发了出场指令？',55,159,43,white,'left',700);
     text('在第 30.2 秒屏蔽 B 的里程计。短时中断和持续中断各安排 3 次。',57,224,22,dim);
     for(let j=0;j<2;j++){
      const x=56+j*600,r=stats[j],col=j?mint:warm;
      box(x,274,565,279,'#183e51',14);
      text(j?'越线后等两车新数据':'仅按位置越线放行',x+26,320,24,white);
      text(r.sent+' / '+r.n,x+24,411,66,col,'left',700,true);
      text('断流中发出场指令  /  实际注入断流',x+26,470,20,dim);
      text('无断流完成 '+r.completed+' / '+r.controls+(j&&r.delay!=null?'     确认等待中位数 '+fmt(r.delay,2)+' 秒':''),x+26,517,18,white);
     }
     const missed=stats.reduce((n,r)=>n+r.attempts-r.n,0);
     text((missed?missed+' 轮未触发断流，已单独记录。':'')+'发出指令不代表车身已经移动。失联后仍需现场确认停车。',58,604,21,white);
    }
    line(g,56,644,1224,644,'#34586c');
    text('仿真观察器记录位置。没有切断真实网络，也没有使用真车。',58,679,17,dim);
   }
   function board(q,x,t,j){
    const z=Math.min(t,q.row.duration_s),[ac,note,bc]=state(q,z),col=j?colors[0]:colors[1];
    box(x,109,590,468,white,14);box(x+21,133,6,31,col,3);
    text(j?'越线后再确认':'越线就放行',x+42,149,24,ink);
    text('A  '+ac,x+560,149,21,colors[0],'right');
    g.save();g.translate(x+15,183);arena(g,560,262,q,z,bounds);g.restore();
    box(x+21,460,548,48,j?'#e4f5ef':'#fdf0e3',8);
    let status=ac==='让行'&&t<inj?'A 在等 B 越过最后冲突段':note;
    if(t>=inj&&t<event(q,'abort')){
     if(j&&t>=event(q,'propose'))status='B 的里程计没有更新，A 继续等';
     else if(!j&&t>=grant) status='B 的里程计没有更新，已给 A 发出场指令';
     else status='收不到 B 的新里程计';
    }
    if(t>=event(q,'abort'))status=t<event(q,'stop_observed')?'请求取消，等待新轮速':'取消后观测到低轮速';
    text(status,x+295,485,20,col,'center',700);
    text('B  '+bc,x+25,543,18,colors[1]);
    const distance=sample(q,z)?.[5];
    text('车心距  '+fmt(distance,3)+' m',x+560,543,18,gray,'right');
   }
   window.releasePicture=t=>{
    if(t<3.8||t>=summary)intro(t>=summary);
    else{
     const held=t>=freeze&&t<resume;
     const s=t<8?start*(t-3.8)/4.2:t<freeze?start+(t-8)*speed:held?grant:
        t<after?grant+(t-resume)*speed:Math.min(maxEnd,end+.1+(t-after)*.7);
     const phase=t<8?'快放至关键帧':held?'定格看指令':t<after?'慢放  /  0.08 倍':s===maxEnd?'末帧':'慢放  /  0.7 倍';
     box(0,0,1280,720,pale);box(0,0,1280,90,navy);
     text('GAZEBO    /    SIM    ·    '+phase,42,25,16,mint);
     text('B 车晚 24 秒出发，A 车在让行点等候',41,61,25,white);
     text('任务计时',1014,45,18,dim,'right');
     text(fmt(s,2)+' s',1232,46,35,white,'right',700,true);
     board(a,40,s,0);board(b,650,s,1);
     const tip=s<inj?'两侧分别运行一次。B 靠近让行点时，监督程序会丢掉 1.2 秒里程计。':
       s<grant?'定位仍在更新。旧轮速尚未超时，两种程序都能看到 B 越过冲突区。':
       s<end?'左侧给 A 发了指令。右侧必须再看到两车新的定位、轮速和雷达，才会放行。':
       '两边都请求取消。此后即便恢复通信，也不会自动续跑。';
     text(tip,41,620,23,ink,'left',700);
     const range=t<8?[0,start]:[start,maxEnd];
     const px=v=>63+1154*(v-range[0])/(range[1]-range[0]);
     line(g,63,671,1217,671,'#c5d5dd',5);
     line(g,63,671,px(s),671,colors[0],5);
     if(t>=8){
       for(const [ts,k] of [[inj,'断流'],[grant,'左侧发指令'],[end,'取消'],[event(a,'restored'),'恢复']]){
        line(g,px(ts),662,px(ts),680,'#a04c24',2);
        text(k,px(ts),ts===grant?653:697,15,'#924322','center');
       }
     }
     circle(g,px(s),671,7,navy,white,2)
    }
    return canvas.toDataURL('image/jpeg',.95).split(',')[1]
   };
   return {total,freeze,after,summary,stats,ids:pair.map(q=>q.row.run),inj,grant,end};
  },preview);
  const count=Math.ceil(info.total*fps-1e-6);
  console.log(JSON.stringify(info),count);
  const checks=[1,6.5,9,info.freeze-1,info.freeze+.5,info.after+1,info.after+3,info.summary+1].map(t=>Math.floor(t*fps));
  if(!preview){proc=encoder();finish=once(proc,'exit');proc.stdin.on('error',()=>{})}
  for(let i=0;i<count;i++){
   if(preview&&!checks.includes(i))continue;
   const bytes=Buffer.from(await page.evaluate(t=>window.releasePicture(t),i/fps),'base64');
   if(preview){fs.writeFileSync(prefix+'-'+String(i).padStart(4,'0')+'.jpg',bytes);continue}
   if(proc.exitCode!==null)throw Error('Encoder stopped');
   await new Promise((ok,err)=>proc.stdin.write(bytes,e=>e?err(e):ok()));
  }
  if(proc){
   proc.stdin.end(); const [exit]=await finish;
   if(exit!==0)throw Error('ffmpeg failed');
   fs.writeFileSync(prefix+'.json',JSON.stringify({...info,fps,frames:count,simulation:true},null,2)+'\n',{flag:'wx'})
  }
 }finally{if(proc&&!proc.stdin.writableEnded)proc.stdin.end();await browser.close()}
}

(gateMode?gateFilm():compose()).catch(e=>{console.error(e);process.exitCode=1});
