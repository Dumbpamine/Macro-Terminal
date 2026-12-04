const fs=require('fs');const H=fs.readFileSync('docs/index.html','utf8');const a=H.indexOf('const ALG=(()=>{'),b=H.indexOf('/* ---------- alokasi ---------- */');const ALG=eval(H.slice(a,b)+';ALG');
const E=JSON.parse(fs.readFileSync(process.argv[2]));const G=ALG.prep(E);
const cases=JSON.parse(fs.readFileSync(process.argv[3]));const out=[];
for(const c of cases){const t=Date.now();const r=ALG.simulate(G,{sel:c.sel?new Set(c.sel):null,base:c.base,cap:c.cap,gross:1,cost_bp:10,minSr:c.min_sr});r.ms=Date.now()-t;out.push(r)}
fs.writeFileSync(process.argv[4],JSON.stringify(out));
