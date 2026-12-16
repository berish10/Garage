// Reads expedition cards from a camera frame, entirely on the device.
// 1) find digit-sized ink blobs on white card faces  2) classify each blob with a small
// neural net  3) join blobs into card values and sort them by ink color.
(function (root) {
"use strict";
function rgb2hsv(r,g,b){var mx=Math.max(r,g,b),mn=Math.min(r,g,b),d=mx-mn,h=0;if(d){if(mx===r)h=((g-b)/d)%6;else if(mx===g)h=(b-r)/d+2;else h=(r-g)/d+4;h*=60;if(h<0)h+=360;}return [h,mx?d/mx:0,mx];}
function segment(rgba,w,h,opt){
  opt=opt||{};
  var n=w*h,ink=new Uint8Array(n),white=new Uint8Array(n),hue=new Float32Array(n);
  // white balance from the brightest pixels (card faces)
  var hist=new Int32Array(256),i,p;
  for(i=0,p=0;i<n;i+=7,p+=28)hist[(rgba[p]+rgba[p+1]*2+rgba[p+2])>>2]++;
  var need=(n/7)*0.08,thr=255,acc=0;for(;thr>60;thr--){acc+=hist[thr];if(acc>=need)break;}
  var sr=0,sg=0,sb=0,sc=0;
  for(i=0,p=0;i<n;i+=7,p+=28){if(((rgba[p]+rgba[p+1]*2+rgba[p+2])>>2)>=thr){sr+=rgba[p];sg+=rgba[p+1];sb+=rgba[p+2];sc++;}}
  var mx0=Math.max(sr,sg,sb)/Math.max(1,sc)||255,kr=mx0/(sr/sc||255),kg=mx0/(sg/sc||255),kb=mx0/(sb/sc||255),kv=250/mx0;
  var wv=opt.whiteV||150;
  var fr=kr*kv,fg=kg*kv,fb=kb*kv;
  for(i=0,p=0;i<n;i++,p+=4){
    var r=rgba[p]*fr,g=rgba[p+1]*fg,b=rgba[p+2]*fb;if(r>255)r=255;if(g>255)g=255;if(b>255)b=255;
    var mx=r>g?(r>b?r:b):(g>b?g:b),mn=r<g?(r<b?r:b):(g<b?g:b),d=mx-mn;
    if(mx>60&&d>=0.17*mx){var hh;if(mx===r)hh=((g-b)/d)%6;else if(mx===g)hh=(b-r)/d+2;else hh=(r-g)/d+4;hh*=60;if(hh<0)hh+=360;hue[i]=hh;ink[i]=1;}
    else if(mx>wv)white[i]=1; else if(mx<110){ink[i]=2;hue[i]=-1;}}
  // integral image of white for context checks
  var W=w+1,iw=new Int32Array(W*(h+1)),ii=new Int32Array(W*(h+1));
  for(var y=0;y<h;y++){var rw=0,ri=0;for(var x=0;x<w;x++){rw+=white[y*w+x];ri+=ink[y*w+x];iw[(y+1)*W+x+1]=iw[y*W+x+1]+rw;ii[(y+1)*W+x+1]=ii[y*W+x+1]+ri;}}
  function sum(I,x0,y0,x1,y1){x0=Math.max(0,x0);y0=Math.max(0,y0);x1=Math.min(w,x1);y1=Math.min(h,y1);return I[y1*W+x1]-I[y0*W+x1]-I[y1*W+x0]+I[y0*W+x0];}
  var lab=new Int32Array(n),comps=[],stack=new Int32Array(n);
  var minH=opt.minH||Math.max(7,h*0.018),maxH=opt.maxH||h*0.16;
  for(var s=0;s<n;s++){if(!ink[s]||lab[s])continue;var id=comps.length+1,sp=0,cls=ink[s];stack[sp++]=s;lab[s]=id;
    var x0=w,y0=h,x1=0,y1=0,area=0,sx=0,sy=0,pix=[];
    while(sp){var q=stack[--sp],qx=q%w,qy=(q-qx)/w;area++;if(pix.length<20000)pix.push(q);
      var a=hue[q]*Math.PI/180;sx+=Math.cos(a);sy+=Math.sin(a);
      if(qx<x0)x0=qx;if(qx>x1)x1=qx;if(qy<y0)y0=qy;if(qy>y1)y1=qy;
      for(var dy=-1;dy<=1;dy++)for(var dx=-1;dx<=1;dx++){var nx=qx+dx,ny=qy+dy;if(nx<0||ny<0||nx>=w||ny>=h)continue;var k=ny*w+nx;if(ink[k]===cls&&!lab[k]){lab[k]=id;stack[sp++]=k;}}}
    comps.push({id:id,x0:x0,y0:y0,x1:x1+1,y1:y1+1,area:area,hue:cls===2?-1:(Math.atan2(sy,sx)*180/Math.PI+360)%360,pix:pix});}
  var out=[];
  comps.forEach(function(c){var cw=c.x1-c.x0,ch=c.y1-c.y0;
    if(ch<minH*0.5||ch>maxH||cw>ch*2.2||cw<2)return;
    var fill=c.area/(cw*ch);if(fill<0.15||fill>0.92)return;
    var m=Math.round(ch*0.35),bx0=c.x0-m,by0=c.y0-m,bx1=c.x1+m,by1=c.y1+m;
    var tot=(Math.min(w,bx1)-Math.max(0,bx0))*(Math.min(h,by1)-Math.max(0,by0));
    var wh=sum(iw,bx0,by0,bx1,by1),ik=sum(ii,bx0,by0,bx1,by1);
    c.ctx=wh/Math.max(1,tot-ik);
    if(c.ctx<0.55)return;
    out.push(c);});
  return {comps:out,w:w,h:h};
}
function hueDist(a,b){var d=Math.abs(a-b)%360;return d>180?360-d:d;}
// merge neighbours on one baseline into words ("10", "x2")
function group(comps){
  var used={},gs=[];comps=comps.slice().sort(function(a,b){return a.x0-b.x0;});
  comps.forEach(function(c){
    var g=null;
    for(var i=0;i<gs.length;i++){var t=gs[i],th=t.y1-t.y0,ch=c.y1-c.y0,H=Math.max(th,ch);
      var ov=Math.min(t.y1,c.y1)-Math.max(t.y0,c.y0);
      if(ov>0.5*Math.min(th,ch)&&c.x0-t.x1<0.45*H&&c.x0-t.x1>-0.3*H&&((t.hue<0)===(c.hue<0))&&(t.hue<0||hueDist(t.hue,c.hue)<25)&&Math.min(th,ch)/H>0.3){g=t;break;}}
    if(g){g.x0=Math.min(g.x0,c.x0);g.y0=Math.min(g.y0,c.y0);g.x1=Math.max(g.x1,c.x1);g.y1=Math.max(g.y1,c.y1);g.parts.push(c);}
    else gs.push({x0:c.x0,y0:c.y0,x1:c.x1,y1:c.y1,hue:c.hue,parts:[c]});});
  return gs;
}

// 24x24 area-averaged glyph + aspect + fill => 578 features
function norm(c,W){
  var gw=c.x1-c.x0,gh=c.y1-c.y0,src=new Uint8Array(gw*gh),i;
  for(i=0;i<c.pix.length;i++){var q=c.pix[i],x=q%W;src[(((q-x)/W)-c.y0)*gw+(x-c.x0)]=1;}
  var k=20/Math.max(gw,gh),tw=Math.max(1,Math.round(gw*k)),th=Math.max(1,Math.round(gh*k));
  var ox=(24-tw)>>1,oy=(24-th)>>1,f=new Float32Array(578);
  for(var ty=0;ty<th;ty++){var sy0=ty*gh/th,sy1=(ty+1)*gh/th;
    for(var tx=0;tx<tw;tx++){var sx0=tx*gw/tw,sx1=(tx+1)*gw/tw,acc=0,area=0;
      for(var y=Math.floor(sy0);y<Math.ceil(sy1);y++){var hy=Math.min(y+1,sy1)-Math.max(y,sy0);
        for(var x2=Math.floor(sx0);x2<Math.ceil(sx1);x2++){var hx=Math.min(x2+1,sx1)-Math.max(x2,sx0);acc+=src[y*gw+x2]*hx*hy;area+=hx*hy;}}
      f[(ty+oy)*24+tx+ox]=acc/area;}}
  f[576]=Math.min(2,gw/gh)/2;f[577]=c.area/(gw*gh);
  return f;

}

var model = null;
function setModel(m) {
  model = { classes: m.classes, L: m.W.map(function (W, li) {
    var nin = W.length, nout = W[0].length, flat = new Float32Array(nin * nout);
    for (var i = 0; i < nin; i++) for (var j = 0; j < nout; j++) flat[i * nout + j] = W[i][j];
    return { w: flat, b: new Float32Array(m.b[li]), nin: nin, nout: nout };
  }) };
}
function classify(f) {
  var x = f;
  for (var l = 0; l < model.L.length; l++) {
    var L = model.L[l], y = new Float32Array(L.b);
    for (var i = 0; i < L.nin; i++) { var v = x[i]; if (!v) continue; var o = i * L.nout; for (var j = 0; j < L.nout; j++) y[j] += v * L.w[o + j]; }
    if (l < model.L.length - 1) for (var k = 0; k < y.length; k++) if (y[k] < 0) y[k] = 0;
    x = y;
  }
  var best = 0, mx = -1e9, sum = 0;
  for (var a = 0; a < x.length; a++) if (x[a] > mx) { mx = x[a]; best = a; }
  for (var b2 = 0; b2 < x.length; b2++) sum += Math.exp(x[b2] - mx);
  return { label: model.classes[best], p: 1 / sum };
}

var COLORS = ["red", "yellow", "green", "blue", "purple", "white"];
function colorOf(h) {
  if (h < 0) return "white";
  if (h < 15 || h >= 335) return "red";
  if (h < 50) return "yellow";
  if (h < 170) return "green";
  if (h < 235) return "blue";
  return "purple";
}

// One frame -> { marks: [{color, kind:"num"|"wager", value, x0,y0,x1,y1}], cards: {color: {nums:[], w:n, x, y}} }
function read(rgba, w, h, opt) {
  opt = opt || {};
  var seg = segment(rgba, w, h, opt), keep = [], minP = opt.minP || 0.6;
  seg.comps.forEach(function (c) {
    if (c.y1 - c.y0 < 9) return;
    var r = classify(norm(c, w));
    c.label = r.label; c.p = r.p;
    if (r.label !== "junk" && r.p >= minP) keep.push(c);
  });
  var marks = [];
  group(keep).forEach(function (g) {
    g.parts.sort(function (a, b) { return a.x0 - b.x0; });
    var s = g.parts.map(function (c) { return c.label; }).join("");
    var m = { color: colorOf(g.hue), hue: g.hue, x0: g.x0, y0: g.y0, x1: g.x1, y1: g.y1 };
    if (s === "10") { m.kind = "num"; m.value = 10; }
    else if (s === "x2") { m.kind = "wager"; m.value = 0; }
    else if (/^[2-9]$/.test(s)) { m.kind = "num"; m.value = Number(s); }
    else return;
    marks.push(m);
  });
  // a "2" with a small same-colored blob right before it is the x2 of a wager card
  marks.forEach(function (m) {
    if (m.kind !== "num" || m.value !== 2) return;
    var H = m.y1 - m.y0;
    for (var i = 0; i < seg.comps.length; i++) {
      var c = seg.comps[i], ch = c.y1 - c.y0, gap = m.x0 - c.x1;
      if (c.x0 >= m.x0 || gap > 0.7 * H || gap < -0.25 * H) continue;
      if (ch < 0.25 * H || ch > 1.1 * H || c.x1 - c.x0 > 1.5 * H) continue;
      if (Math.min(c.y1, m.y1) - Math.max(c.y0, m.y0) < 0.3 * ch) continue;
      if ((c.hue < 0) !== (m.hue < 0) || (c.hue >= 0 && hueDist(c.hue, m.hue) > 30)) continue;
      if (/^[0-9]$/.test(c.label) && c.p >= minP) continue;
      m.kind = "wager"; m.value = 0; m.x0 = Math.min(m.x0, c.x0); break;
    }
  });
  // stray marks: real card digits in one frame are all about the same height
  var hs = marks.map(function (m) { return m.y1 - m.y0; }).sort(function (a, b) { return a - b; });
  if (hs.length >= 4) {
    var med = hs[hs.length >> 1];
    marks = marks.filter(function (m) { var hh = m.y1 - m.y0; return hh >= 0.68 * med && hh <= 1.6 * med; });
  }
  var cards = {};
  COLORS.forEach(function (col) {
    var ms = marks.filter(function (m) { return m.color === col; });
    if (ms.length < 2) return; // every card shows its value in two corners; one lone mark is noise
    var nums = [], byVal = {}, sx = 0, sy = 0;
    ms.forEach(function (m) {
      sx += (m.x0 + m.x1) / 2; sy += (m.y0 + m.y1) / 2;
      if (m.kind === "num") { (byVal[m.value] = byVal[m.value] || []).push(m); if (nums.indexOf(m.value) === -1) nums.push(m.value); }
    });
    // offset between the two corner marks of one card, learned from numbers seen twice
    var vx = 0, vy = 0, nv = 0;
    Object.keys(byVal).forEach(function (k) {
      var a = byVal[k]; if (a.length !== 2) return;
      var l = a[0].x0 < a[1].x0 ? a[0] : a[1], r = l === a[0] ? a[1] : a[0];
      vx += r.x0 - l.x0; vy += r.y0 - l.y0; nv++;
    });
    var wm = ms.filter(function (m) { return m.kind === "wager"; }).sort(function (a, b) { return a.x0 - b.x0; }), wagers = 0;
    if (nv) {
      vx /= nv; vy /= nv;
      var used = [];
      wm.forEach(function (m, i) {
        if (used[i]) return; wagers++;
        var hh = m.y1 - m.y0;
        for (var j = i + 1; j < wm.length; j++) {
          if (!used[j] && Math.abs(wm[j].x0 - m.x0 - vx) < hh && Math.abs(wm[j].y0 - m.y0 - vy) < hh * 0.6) { used[j] = 1; break; }
        }
      });
    } else wagers = Math.ceil(wm.length / 2);
    // grey ink is the noisiest (shadows, print), so a white-expedition number must show both corners
    if (col === "white") { nums = nums.filter(function (v) { return byVal[v].length >= 2; }); if (wm.length < 2) wagers = 0; }
    if (!nums.length && !wagers) return;
    nums.sort(function (a, b) { return a - b; });
    cards[col] = { nums: nums, w: Math.min(3, wagers), x: sx / ms.length / w, y: sy / ms.length / h };
  });
  return { marks: marks, cards: cards, comps: seg.comps };
}

function scoreExpedition(nums, w) {
  var count = nums.length + w;
  if (count === 0) return 0;
  var sum = 0; for (var i = 0; i < nums.length; i++) sum += nums[i];
  return (sum - 20) * (1 + w) + (count >= 8 ? 20 : 0);
}

root.LC = { read: read, setModel: setModel, scoreExpedition: scoreExpedition, COLORS: COLORS, segment: segment, group: group, norm: norm, classify: classify };
})(typeof module !== "undefined" ? module.exports : window);
