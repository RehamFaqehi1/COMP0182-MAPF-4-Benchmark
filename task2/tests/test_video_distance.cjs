// Run with node tests/test_video_distance.cjs. No network, media or ROS required.
const fs=require('node:fs'), vm=require('node:vm'), path=require('node:path'), assert=require('node:assert/strict')
const page=fs.readFileSync(path.join(__dirname,'..','scripts','video_distance.html'),'utf8')
const code=page.match(/<script id="metric">([\s\S]+?)<\/script>/)[1]
const {calibration,distance}=vm.runInNewContext(code+'\n;({calibration,distance})')
const project=([x,y])=>[(220*x+40*y+81)/(1+.022*x+.13*y),(39*x+203*y+96)/(1+.022*x+.13*y)]
const corners=[[0,0],[4,0],[4,2],[0,2]].map(project)
const map=calibration(corners,4,2,1152,648)
for(let i=0;i<=40;i++){
 const a=[i/10,2-i/20], b=[1,1]
 const r=distance(map,project(a),project(b))
 assert(Math.abs(r.m-Math.hypot(a[0]-1,a[1]-1))<1e-9)
 assert(Math.hypot(r.A[0]-a[0],r.A[1]-a[1])<1e-9)
}
assert.throws(()=>calibration(corners,0,2,1152,648))
assert.throws(()=>calibration(corners,NaN,2,1152,648))
assert.throws(()=>calibration(corners.slice().reverse(),4,2,1152,648))
assert.throws(()=>calibration([corners[0],corners[2],corners[1],corners[3]],4,2,1152,648))
assert.throws(()=>calibration(corners.map(()=>[1,2]),4,2,1152,648))
assert.throws(()=>map(project([4.01,.1])))
assert.throws(()=>map([NaN,0]))
console.log('PASS: 41 projected pairs and 7 invalid calibration/measurement cases')
