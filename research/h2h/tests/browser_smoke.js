/* Headless JS smoke test: minimal DOM adapter, no network/media decoder. */
'use strict';
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
class Element {
  constructor(id=''){this.id=id;this.value='';this.children=[];this.textContent='';this.src='';this.currentTime=0;this.duration=60;this.paused=true;this.files=[];this.tagName='DIV';}
  append(...c){this.children.push(...c);}
  replaceChildren(...c){this.children=c;}
  pause(){this.paused=true;}
  play(){this.paused=false;return Promise.resolve();}
  removeAttribute(name){delete this[name];}
  load(){}
  click(){if(this.onclick)this.onclick();}
}
const elements = {};
for(const m of html.matchAll(/id="([^"]+)"/g))elements[m[1]]=new Element(m[1]);
Object.assign(elements.fps,{value:'60'});elements.lineFps.value='240';elements.offset.value='0';elements.label.value='H';elements.rate.value='1';elements.eventFrame.value='0';
const checks=['serve','toss','dead','offscreen'].map(value=>({value,checked:false}));
const document={getElementById:id=>elements[id],createElement:()=>new Element(),
 querySelectorAll:q=>q==='.tag:checked'?checks.filter(c=>c.checked):checks,addEventListener:()=>{}};
const saved=new Map();
const context=vm.createContext({document,localStorage:{setItem:(k,v)=>saved.set(k,v),getItem:k=>saved.get(k)||null},
 console,Blob,URL,confirm:()=>true,setTimeout:()=>{}});
vm.runInContext(scripts.join('\n'),context,{timeout:2000});
const result=vm.runInContext(`(()=>{
 restore(blank()); $('mainVideo').src='blob:fake'; doc.video='synthetic.mp4';
 $('rally').value='r1'; $('stroke').value='FH'; $('player').value='near';
 $('mainVideo').currentTime=1; saveEvent('H');
 $('mainVideo').currentTime=1.5; saveEvent('B');
 const bounce=doc.events.find(e=>e.label==='B');
 if(bounce.frame!==90)throw Error('main frame wrong');
 edit(bounce); $('label').value='H'; $('speed').value='10'; saveEvent();
 if(doc.events[1].call!==undefined)throw Error('stale bounce field');
 edit(doc.events[1]);$('label').value='B';saveEvent();
 lineName='line.mp4';$('lineVideo').src='blob:fake';setMode('line');
 $('lineVideo').currentTime=1;$('offset').value='0.5';$('call').value='out';
 $('distance').value='0-10 cm';$('line').value='baseline';$('link').value='';lineSave();
 const out=exportDocument();
 if(out.events[1].line_observations[0].frame!==240)throw Error('line frame wrong');
 if(out.events[1].call_source!=='line_camera')throw Error('provenance missing');
 if(out.line_cameras['line.mp4'].offset_seconds!==0.5)throw Error('offset not saved');
 if(nearestBounce().frame!==90)throw Error('offset link wrong');
 setMode('main');$('mainVideo').currentTime=1;step(10);
 if(Math.round($('mainVideo').currentTime*60)!==70)throw Error('step wrong');
 persist();return {document:out,autosave:JSON.parse(localStorage.getItem(STORAGE_KEY)),schema:EXPORT_SCHEMA};
})()`,context,{timeout:2000});
process.stdout.write(JSON.stringify(result));
