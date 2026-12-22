// Newest version when online, saved copy when offline.
// The vocal splitter (models/ and ort/) is big and never changes, so it is downloaded once and kept in its own cache.
const C='first-mix-v2',BIG='first-mix-splitter-v1',F=['./','manifest.webmanifest','icon-180.png','icon-192.png','icon-512.png','stems.js'];
self.addEventListener('install',e=>{self.skipWaiting();e.waitUntil(caches.open(C).then(c=>c.addAll(F)))});
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x!==C&&x!==BIG).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{const r=e.request,u=new URL(r.url);if(r.method!=='GET'||u.origin!==location.origin)return;
 if(/\/(models|ort)\//.test(u.pathname)){e.respondWith(caches.open(BIG).then(c=>c.match(r).then(hit=>hit||fetch(r).then(x=>{if(x.ok)e.waitUntil(c.put(r,x.clone()));return x}))));return}
 const key=r.mode==='navigate'?'./':r;
 e.respondWith(fetch(r).then(x=>{if(x.ok){const y=x.clone();e.waitUntil(caches.open(C).then(c=>c.put(key,y)))}return x}).catch(()=>caches.match(key)))});
