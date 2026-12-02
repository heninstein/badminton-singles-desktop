"use strict";
const $ = id => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
let capabilities;
let result, selected = 0, busy = false, generation = 0, name = "", objectUrl;
const pct = (n,d) => d ? (100*n/d).toFixed(1)+"%" : "—";
const time = t => {
    const tenths = Math.round(t*10);
    return Math.floor(tenths/600)+":"+String(((tenths%600)/10).toFixed(1)).padStart(4,"0");
};

function element(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
}
function linkTime(text, t, index, focusVideo=false) {
    const button = element("button", text);
    button.dataset.seek=t;
    button.onclick = () => {
        video.currentTime = t;
        video.pause();
        if(focusVideo)video.scrollIntoView({block:"nearest"});
        const segment = index ?? result?.report.findIndex(row=>t>=row.start && t<row.end);
        if (segment>=0 && segment!==selected) { selected = segment; renderFixed(); }
    };
    return button;
}
function metric(text, label) {
    const box = element("div", undefined, "metric");
    box.append(element("b", text), element("small", label));
    $("overview").append(box);
}
function meter(text, numerator, denominator, tone = "") {
    const row = element("div", undefined, "chart-row " + tone);
    const track = element("span", undefined, "meter");
    const fill = element("span", undefined, "fill");
    fill.style.width = (denominator ? 100*numerator/denominator : 0) + "%";
    track.append(fill);
    row.append(element("span",text),track,element("small",denominator ? pct(numerator,denominator) : "—"));
    return row;
}

function replyCourt(replies) {
    const wrap=element("div",undefined,"reply-plot");
    const court=element("div",undefined,"reply-court");
    for(const e of replies) {
        if(e.x<0 || e.x>6.1 || e.depth<0 || e.depth>6.7)continue;
        const label=time(e.t)+" "+e.action+"，对手距网 "+e.depth.toFixed(1)+" 米";
        const dot=linkTime("",e.t,undefined,true);
        dot.className="reply-dot";
        if(e.action.includes("高远")||e.action.includes("高弧")||e.action.includes("挑球"))dot.classList.add("high-arc");
        dot.title=label;dot.setAttribute("aria-label",label);
        dot.style.left=(100*e.x/6.1)+"%";
        dot.style.top=(100*e.depth/6.7)+"%";
        court.append(dot);
    }
    wrap.append(element("small","球网"),court,element("small","底线 · 接球队员视角"));
    return wrap;
}
function renderCoaching(data) {
    const box=$("advice"), chain=$("rally-shots");
    box.replaceChildren();chain.replaceChildren();
    if(!data.segments.length)return;
    if(data.profile==="positions"){
        box.append(element("p","完整复盘会结合击球动作、球路和对手下一拍生成双方建议。"));
        return;
    }
    if(!data.coaching)return;
    const sides=element("div",undefined,"coach-grid");
    data.coaching.forEach((p,side)=>{
        const card=element("article",undefined,"coach-card "+(side?"far":"near"));
        card.append(element("h3",side?"远端打法":"近端打法"),element("p",p.reading,"reading"));
        if(p.receive)card.append(element("p",p.receive));
        if(p.recovery)card.append(element("p",p.recovery));
        const evidence=element("div",undefined,"coach-links");
        for(const e of p.examples)evidence.append(linkTime(time(e.t)+"–"+time(e.end)+" · "+e.label,e.t,undefined,true));
        card.append(evidence,element("h4","怎么练"),element("p",p.exercise),
            element("h4","怎么检查"),element("p",p.measure));
        if(p.replies.length)card.append(element("h4","对手下一拍脚点"),replyCourt(p.replies),
            element("small","金色表示高弧线出球，青色表示其余球路。"));
        const groups=Object.entries(p.counts).sort((a,b)=>b[1]-a[1]);
        if(groups.length){
            const detail=element("details");
            const total=groups.reduce((n,[,count])=>n+count,0);
            detail.append(element("summary","击球动作构成 · "+total+" 次候选"));
            for(const [label,count] of groups)detail.append(meter(label+" · "+count,count,total));
            card.append(detail);
        }
        sides.append(card);
    });
    const source=element("a","BWF 教练教育手册 · 单打战术");
    source.href=data.coaching[0].source;
    source.target="_blank";source.rel="noopener noreferrer";
    box.append(sides,element("p","依据连续触球、可见球路和接球动作分析本片。细球种均为候选。样本较少时，仅给片内观察。"),source);
    if(data.report.some(row=>row.shots.length))chain.append(element("p","点击任意候选触球可回看。遮挡或漏检时，序列可能缺拍。"));
    for(const [i,row] of data.report.entries()){
        if(!row.shots.length)continue;
        const list=element("div",undefined,"rally-row");
        list.append(element("h4",time(row.start)+"–"+time(row.end)+
            (data.segments[i].kind==="rally_candidate"?" · 候选回合":" · 其他片段")));
        const chips=element("div",undefined,"rally-chips");
        for(const hit of row.shots){
            const button=linkTime((hit.side?"远端":"近端")+" "+hit.action+" "+time(hit.t),hit.t,i,true);
            button.className=hit.side?"far":"near";
            button.title=hit.action_basis;
            chips.append(button);
        }
        list.append(chips);
        const pull=(row.exchanges||[]).filter(e=>e.move>=1 && e.time<=1.35)
            .reduce((best,e)=>!best||e.move/e.time>best.move/best.time?e:best,null);
        if(pull)list.append(linkTime(time(pull.t)+" · "+(pull.side?"远端":"近端")+
            "出球后，对手约 "+pull.time.toFixed(2)+" 秒内移动 "+pull.move.toFixed(1)+" 米接球",pull.t,i,true));
        chain.append(list);
    }
}

function coverageTimeline(data) {
    const seconds=Math.max(2, Math.ceil(data.duration/72));
    const buckets=Array.from({length:Math.ceil(data.duration/seconds)}, (_,i)=>({
        start:i*seconds,end:Math.min(data.duration,(i+1)*seconds),
        total:0,near:0,far:0,ball:0,frames:0
    }));
    const pointBucket=t=>buckets[Math.floor(t/seconds)];
    for(const section of data.segments){
        for(const [t,people] of section.result.samples){
            const bucket=pointBucket(t);
            if(!bucket)continue;
            bucket.total++;
            if(people[0]&&!people[0][5])bucket.near++;
            if(people[1]&&!people[1][5])bucket.far++;
        }
        for(const [t] of section.result.ball) {
            const bucket=pointBucket(t);
            if(bucket)bucket.ball++;
        }
        const fps=section.result.fps;
        const first=Math.floor(section.start/seconds);
        const last=Math.min(buckets.length-1,Math.floor(section.end/seconds));
        for(let i=first;i<=last;i++){
            const bucket=buckets[i];
            const start=Math.max(bucket.start,section.start);
            const end=Math.min(bucket.end,section.end);
            if(end>start)bucket.frames+=Math.ceil(end*fps-1e-7)-Math.ceil(start*fps-1e-7);
        }
    }
    const wrap=element("div",undefined,"coverage-panel");
    wrap.append(element("h3","识别覆盖时间轴"),
        element("p","每格 "+seconds+" 秒。颜色越深，覆盖越高。点任意色块定位原片。"));
    const tracks=[["近端脚点","near","total",146],["远端脚点","far","total",190]];
    if(data.profile!=="positions")tracks.push(["球轨","ball","frames",39]);
    for(const [label,key,denominator,hue] of tracks) {
        const lane=element("div",undefined,"coverage-lane");
        const cells=element("div",undefined,"coverage-cells");
        for(const row of buckets){
            const ratio=row[denominator] ? Math.min(1,row[key]/row[denominator]) : 0;
            const details=label+" "+time(row.start)+"–"+time(row.end)+" · "+
                (row[denominator]?row[key]+"/"+row[denominator]+" ("+pct(row[key],row[denominator])+")":"未获得有效区间");
            const tile=linkTime("",row.start);
            tile.title=details;tile.setAttribute("aria-label",details);
            tile.style.setProperty("--tile-shade",row[denominator]?"hsl("+hue+" 42% "+(91-52*ratio)+"%)":"#edf0ee");
            tile.style.flexGrow=row.end-row.start;
            cells.append(tile);
        }
        lane.append(element("span",label),cells);
        wrap.append(lane);
    }
    if(data.cuts?.length){
        const cuts=element("div",undefined,"cut-list");
        cuts.append(element("span","剪辑接缝"));
        for(const t of data.cuts) cuts.append(linkTime(time(t),t));
        wrap.append(cuts);
    }
    return wrap;
}
function renderFixed() {
    const {report, duration, segments, skipped} = result;
    const active = report.reduce((sum,r)=>sum+r.end-r.start,0);
    const shots = report.reduce((sum,r)=>sum+r.shots.length,0);
    const balls = report.reduce((sum,r)=>sum+r.ball_points,0);
    const frames = report.reduce((sum,r)=>sum+r.frames,0);
    const positions = result.profile==="positions";
    $("overview").replaceChildren();
    if(result.synthetic) metric("合成示意","演示数据");
    metric(time(duration),"录像时长");
    metric(pct(active,duration),"已分析时长占比");
    metric(positions || !report.length ? "—" : shots,"疑似击球");
    metric(positions?"未分析":pct(balls,frames),"有效区间内球轨覆盖");
    if(result.partial_court) $("overview").append(element("p","部分片段使用可见短发球线自动标定。"));
    if(result.benchmark) {
        const b=result.benchmark;
        const note=element("p","样本标注对照 · 检出位置正确 "+pct(b.matched,b.predictions_on_labelled_frames)
            +" · 可见羽球找回 "+pct(b.matched,b.visible_ball_frames)+"（20 像素容差）");
        note.style.gridColumn="1 / -1";
        $("overview").append(note);
    }
    $("timeline").replaceChildren();
    report.forEach((r,i)=>{
        const b=linkTime(time(r.start)+"–"+time(r.end),r.start,i);
        if(i===selected)b.className="selected";
        $("timeline").append(b);
    });
    const pane = $("segment");
    pane.replaceChildren();
    if(segments.length) pane.append(coverageTimeline(result));
    const r=report[selected];
    if (r) {
        pane.append(element("h3","当前片段 · "+time(r.start)+"–"+time(r.end)),
            positions?element("p","站位速览只计算脚点"):meter("球轨覆盖",r.ball_points,r.frames));
        const charts=element("div",undefined,"position-charts");
        r.players.forEach((player,index)=>{
            const {valid, total, zones, distance_m: distance} = player;
            const side = index ? "远端" : "近端";
            const chart=element("div",undefined,"position-card");
            chart.append(element("h3",side+"六区站位"),meter("有效脚点",valid,total),
                element("p",distance == null ? "暂无连续移动数据" : "可追踪 "+player.tracked_s+" 秒 · 移动估计 "+distance+" 米"));
            const labels = ["左前","右前","左中","右中","左后","右后","区外"];
            const counted = Object.values(zones).reduce((a,b)=>a+b,0);
            const court=element("div",undefined,"zone-court");
            for(const zone of labels.slice(0,6)) {
                const n=zones[zone]||0;
                const cell=element("div",zone+"　"+pct(n,counted),"zone-cell");
                cell.style.background="hsl(144 42% "+(counted?96-41*n/counted:96)+"%)";
                cell.title=n+" 个脚点";
                court.append(cell);
            }
            chart.append(court);
            if(zones["区外"])chart.append(element("small","区外 "+zones["区外"]+" 个脚点"));
            charts.append(chart);
        });
        pane.append(charts);
        if(!positions) pane.append(element("h3","候选击球时间轴"));
        const events = element("div",undefined,"events");
        for(const h of r.shots) {
            const basis = h.evidence==="flight_interpolated" ? "按短时遮挡估计" :
                h.evidence==="flight_reach" ? "球路与触球范围" : "球路与球员位置";
            const event=linkTime(time(h.t)+" · "+(h.side?"远端":"近端")+" "+h.action,h.t);
            event.title=basis+"。"+h.action_basis;
            events.append(event);
        }
        if(!r.shots.length)events.append(element("p","这个片段未识别到候选击球。"));
        if(!positions)pane.append(events);
    }
    const quality = $("quality");
    quality.replaceChildren(element("h3","未分析区间"));
    for(const v of skipped || []) quality.append(linkTime(time(v.start)+"–"+time(v.end)+" · "+v.reason,v.start));
    if(!skipped?.length) quality.append(element("p","没有标记为跳过的区间。"));
    if(!segments.length) {
        pane.append(element("p","画面中的场线证据不足，本次没有生成站位或球轨统计。"));
    }
}
function nearest(list, t, getTime) {
    let low = 0, high = list.length;
    while(low<high) {
        const mid=(low+high)>>1;
        if(getTime(list[mid])<t)low=mid+1;else high=mid;
    }
    return [list[low-1],list[low]].filter(Boolean)
        .sort((a,b)=>Math.abs(getTime(a)-t)-Math.abs(getTime(b)-t))[0];
}
function overlay() {
    if (!video.videoWidth) {
        canvas.getContext("2d").clearRect(0,0,canvas.width,canvas.height);
        return;
    }
    if(canvas.width!==video.videoWidth)canvas.width=video.videoWidth;
    if(canvas.height!==video.videoHeight)canvas.height=video.videoHeight;
    const ctx=canvas.getContext("2d"), t=video.currentTime;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if(!result)return;
    const data=result.segments.find(s=>t>=s.start&&t<=s.end)?.result;
    if(!data)return;
    if(data.corners?.length===4){
        ctx.beginPath();
        data.corners.forEach(([x,y],i)=>ctx[i?"lineTo":"moveTo"](x*canvas.width,y*canvas.height));
        ctx.closePath();ctx.strokeStyle="#e8ff82a8";ctx.lineWidth=2;ctx.stroke();
    }
    const player=nearest(data.samples,t,r=>r[0]);
    if(player&&Math.abs(player[0]-t)<.26) player[1].forEach((p,i)=>{
        if(!p||p[5])return;
        ctx.fillStyle=i?"#f6a267":"#d7fc69";ctx.beginPath();ctx.arc(p[2],p[3],5,0,2*Math.PI);ctx.fill();
    });
    const ball=nearest(data.ball||[],t,r=>r[0]);
    if(ball&&Math.abs(ball[0]-t)<.55/data.fps){
        ctx.strokeStyle="#ffdf55";ctx.lineWidth=2;ctx.beginPath();ctx.arc(ball[1],ball[2],6,0,2*Math.PI);ctx.stroke();
    }
}
video.addEventListener("timeupdate",overlay);
video.addEventListener("seeked",overlay);
if (video.requestVideoFrameCallback) {
    const frame=()=>{overlay();video.requestVideoFrameCallback(frame)};
    video.requestVideoFrameCallback(frame);
}
function setSource(url,title) {
    if(objectUrl)URL.revokeObjectURL(objectUrl);
    objectUrl=url.startsWith("blob:")?url:undefined;
    name=title;
    $("name").textContent=title;
    canvas.getContext("2d").clearRect(0,0,canvas.width,canvas.height);
    video.src=url;
    result=undefined;selected=0;overlay();
    for(const id of ["overview","advice","rally-shots","segment","quality","timeline"])$(id).replaceChildren();
    for(const id of ["html","csv","json"])$(id).disabled=true;
}
function show(data) {
    result=data;
    renderFixed();
    renderCoaching(data);
    const hasReport=data.segments.length>0;
    $("state").textContent=data.synthetic ? "合成示例 · 用于展示图表和回看" : hasReport
        ? "分析完成 · "+(data.profile==="positions"?"站位速览":"固定机位")+(data.partial_court?" · 短发球线自动标定":"")
        : "未生成复盘 · 无法可靠标定球场";
    for(const id of ["html","csv"])$(id).disabled=!hasReport;
    $("json").disabled=false;
    overlay();
}
function updateModelState(){
    const mode=$("profile").value;
    const missing=capabilities?.[mode+"_missing"]||[];
    $("model-state").hidden=!missing.length;
    if(missing.length)$("model-state").textContent="缺少模型 "+missing.join("、")+"。运行 download_models.py 后刷新。合成战报无需模型。";
    $("file").disabled=busy||Boolean(missing.length);
}
fetch("/capabilities").then(r=>r.ok?r.json():null).then(data=>{
    capabilities=data;updateModelState();
}).catch(()=>{});
$("profile").onchange=updateModelState;
async function loadSample(sample="demo"){
    const current=++generation;
    const sources={
        demo:["/demo.mp4","/demo-example","合成战报示例"],
        club:["/club60.mp4","/club-example","业余球馆实拍 · 60 秒"],
        match3:["/match3.mp4","/match3-example","match3-60s"]
    };
    const [videoUrl,api,title]=sources[sample];
    $("state").textContent="正在加载示例…";
    try {
        const response=await fetch(api);
        const data=await response.json();
        if(!response.ok)throw Error(data.error);
        if(current===generation){setSource(videoUrl,title);show(data);}
    } catch(error){if(current===generation)$("state").textContent=error.message;}
}
$("sample").onclick=()=>loadSample();
const example=new URLSearchParams(location.search).get("sample");
if(["demo","club","match3"].includes(example))loadSample(example);
$("file").onchange=async event=>{
    const file=event.target.files[0];
    event.target.value="";
    if(!file||busy)return;
    setSource(URL.createObjectURL(file),file.name);
    await analyze(file);
};
async function analyze(file) {
    const profile=$("profile").value;
    generation++;busy=true;
    for(const id of ["file","sample","profile"])$(id).disabled=true;
    $("progress").hidden=false;$("progress").value=0;
    $("state").textContent="正在读取录像…";
    try {
        const response=await fetch("/auto-analyze",{method:"POST",headers:{"X-Singles":"1","X-Options":JSON.stringify({profile})},body:file});
        const job=await response.json();
        if(!response.ok)throw Error(job.error);
        for(;;) {
            await new Promise(resolve=>setTimeout(resolve,900));
            const status=await fetch("/status",{cache:"no-store"});
            if(!status.ok)throw Error("本机服务未响应");
            const data=await status.json();
            if(data.job!==job.job)throw Error("任务已变化");
            if(data.status==="error")throw Error(data.error);
            if(data.status==="done"){show(data.result);break;}
            const fraction=Math.max(0,Math.min(1,data.fraction||0));
            $("progress").value=fraction;
            $("state").textContent=(data.phase||"分析录像")+" · "+Math.floor(fraction*100)+"%";
        }
    } catch(error) { $("state").textContent=error.message; }
    finally {
        busy=false;$("progress").hidden=true;
        for(const id of ["sample","profile"])$(id).disabled=false;
        updateModelState();
    }
}
function download(content,type,ext){
    const url=URL.createObjectURL(new Blob([content],{type})),a=element("a");
    a.href=url;a.download=name+"-复盘."+ext;a.click();setTimeout(()=>URL.revokeObjectURL(url),2500);
}
$("json").onclick=()=>download(JSON.stringify(result),"application/json","json");
$("csv").onclick=()=>{
    const rows=result.profile==="positions"
        ? [["片段起点","片段终点","一侧","有效脚点","总采样","移动估计（米）"],
            ...result.report.flatMap(r=>r.players.map((p,i)=>[r.start,r.end,i?"远端":"近端",p.valid,p.total,p.distance_m??""]))]
        : [["片段起点","片段终点","击球时间","一侧","脚点区域","动作","动作依据","触球依据"],
            ...result.report.flatMap(r=>r.shots.map(s=>[r.start,r.end,s.t,s.side?"远端":"近端",s.zone,s.action,s.action_basis,s.evidence]))];
    download("\ufeff"+rows.map(r=>r.map(field=>'"'+String(field??"").replaceAll('"','""')+'"').join(",")).join("\r\n"),"text/csv","csv");
};
$("html").onclick=async()=>{
    try {
        const css=await fetch("/auto.css");
        if(!css.ok)throw Error("无法读取战报样式");
        const report=element("main");
        report.append(element("h1",name),element("p","单打录像复盘 · "+(result.profile==="positions"?"站位速览":"固定机位")));
        const player=element("video",undefined,"report-player");
        player.id="report-video";player.controls=true;player.preload="metadata";
        if(video.getAttribute("src")==="/match3.mp4")player.src="match3-60s.mp4";
        if(result.synthetic)player.src="synthetic.mp4";
        const file=element("input");file.type="file";file.accept="video/*";file.id="report-file";
        const label=element("label","载入本地录像以回看 ");
        label.append(file);
        const replay=element("section");replay.append(element("h2","录像回看"),player,label);
        for(const [id,title] of [["advice","双方打法与训练"],["rally-shots","回合逐拍"],
                ["overview","识别摘要"],["segment","识别图表"],["quality","使用边界"]]){
            if(!$(id).childElementCount)continue;
            const section=element("section"), content=$(id).cloneNode(true);
            section.append(element("h2",title),content);report.append(section);
            if(id==="advice")report.append(replay);
        }
        if(!report.contains(replay))report.prepend(replay);
        const script=`const video=document.getElementById('report-video');
let url;
document.getElementById('report-file').onchange=e=>{
    if(!e.target.files.length)return;
    if(url)URL.revokeObjectURL(url);
    url=URL.createObjectURL(e.target.files[0]);video.src=url;
};
document.addEventListener('click',e=>{
    const button=e.target.closest('button[data-seek]');
    if(button&&video.getAttribute('src')){
        const seek=()=>{video.currentTime=Number(button.dataset.seek);video.pause();};
        if(video.readyState)seek();else video.addEventListener('loadedmetadata',seek,{once:true});
        video.scrollIntoView({block:'nearest'});
    }else if(button)document.getElementById('report-file').focus();
});`;
        download("<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>单打复盘</title><style>"+await css.text()+"</style>"+report.outerHTML+"<script>"+script+"</"+"script></html>","text/html","html");
    } catch(error) { $("state").textContent=error.message; }
};

