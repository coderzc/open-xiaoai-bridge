import CodeMirror from 'codemirror'
import 'codemirror/lib/codemirror.css'
import 'codemirror/theme/material.css'
import 'codemirror/mode/javascript/javascript'
import 'codemirror/addon/edit/matchbrackets'
import 'codemirror/addon/edit/closebrackets'
import 'codemirror/addon/hint/show-hint'
import 'codemirror/addon/hint/show-hint.css'
import {js_beautify} from 'js-beautify/js/lib/beautify'

const members = {
  http: 'get post',
  text: 'length includes startsWith endsWith indexOf lastIndexOf slice substring at trim trimStart trimEnd split replace replaceAll match matchAll search repeat padStart padEnd toLowerCase toUpperCase',
  Math: 'round ceil floor trunc abs min max pow sqrt random sign log sin cos tan PI E',
  JSON: 'parse stringify',
  Number: 'isFinite isInteger isNaN parseFloat parseInt',
  Object: 'keys values entries fromEntries assign freeze hasOwn',
  Array: 'isArray from of',
  Date: 'now parse UTC',
  String: 'fromCharCode fromCodePoint raw'
}
const globals = 'text env secrets http sleep Math JSON Date Array Object String Number Boolean RegExp Map Set BigInt Error encodeURIComponent decodeURIComponent parseInt parseFloat isNaN isFinite const let if else return try catch throw for of while function new true false null undefined typeof'
function hints(cm) {
  const pos = cm.getCursor()
  if (/comment|string|regexp/.test(cm.getTokenTypeAt(pos) || '')) return
  const before = cm.getLine(pos.line).slice(0,pos.ch)
  const [,owner,word] = /(?:([\w$]+)\??\.)?([\w$]*)$/.exec(before)
  if (!owner && before.endsWith('.')) return
  let words
  if (owner === 'env' || owner === 'secrets') {
    words = Array.from(document.querySelectorAll(owner === 'env' ? '#envRows .envName' : '#envRows .secretName'),el=>el.textContent)
      .filter(name=>/^[A-Za-z_][A-Za-z0-9_]*$/.test(name))
  } else if (owner) {
    if (!Object.prototype.hasOwnProperty.call(members,owner)) return
    words = members[owner].split(' ')
  } else {
    const locals = [...cm.getValue().matchAll(/\b(?:const|let|var|function)\s+([\w$]+)/g)].map(m=>m[1])
    words = [...new Set([...globals.split(' '),...locals])]
  }
  const list = words.filter(w=>w.startsWith(word) && w!==word).map(w=>{
    if (owner !== 'http') return w
    const text = w==='get' ? 'get("")' : 'post("", {})'
    return {text,displayText:w==='get'?'get(url)':'post(url, data)',hint(editor,data){
      editor.replaceRange(text,data.from,data.to)
      editor.setCursor(data.from.line,data.from.ch+w.length+2)
    }}
  })
  return {list,from:CodeMirror.Pos(pos.line,pos.ch-word.length),to:pos}
}
window.createScriptEditor = function(source) {
  function complete(cm) {
    const suggestions = hints(cm)
    if (!suggestions?.list.length) {
      cm.closeHint()
      return
    }
    cm.showHint({hint:hints,completeSingle:false})
  }
  function format(cm) {
    const code = js_beautify(cm.getValue(),{indent_size:2,max_preserve_newlines:2})
    if (code!==cm.getValue()) cm.replaceRange(code,{line:0,ch:0},{line:cm.lastLine(),ch:cm.getLine(cm.lastLine()).length})
    cm.focus()
  }
  const cm=CodeMirror.fromTextArea(source,{
    mode:'javascript',theme:'material',lineNumbers:true,lineWrapping:true,
    indentUnit:2,tabSize:2,matchBrackets:true,autoCloseBrackets:true,
    screenReaderLabel:'handle 函数体',
    extraKeys:{'Ctrl-Space':complete,'Shift-Alt-F':format}
  })
  cm.on('change',(_,change)=>{
    if(change.origin==='setValue') return
    cm.save()
    source.dispatchEvent(new Event('input',{bubbles:true}))
  })
  cm.on('changes',(_,changes)=>{
    const last = changes[changes.length-1]
    if (!['+input','paste','*compose','+compose'].includes(last.origin)) return
    const pos = cm.getCursor()
    const before = cm.getLine(pos.line).slice(0,pos.ch)
    if (cm.somethingSelected() || !/[A-Za-z_$.]$/.test(before)) {
      cm.closeHint()
      return
    }
    complete(cm)
  })
  const button=document.getElementById('formatCode')
  button.disabled=false
  button.onclick=()=>format(cm)
  return {
    load(value){ cm.setValue(value); cm.clearHistory();cm.scrollTo(0,0) },
    refresh(){requestAnimationFrame(()=>cm.refresh())},
    readOnly(flag){cm.setOption('readOnly',flag)}
  }
}
