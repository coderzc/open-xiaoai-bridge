const {buildSync} = require('esbuild')
const fs = require('node:fs')
const {gzipSync} = require('node:zlib')
const licenses = ['codemirror','js-beautify'].map(name =>
  fs.readFileSync('node_modules/'+name+'/LICENSE','utf8')).join('\n')
const result = buildSync({
  entryPoints:['editor.js'], bundle:true, minify:true, write:false,
  outfile:'bundle.js', banner:{js:'/*!\n'+licenses+'\n*/'},
  metafile:true, target:'es2020'
})
for (const input of Object.keys(result.metafile.inputs)) {
  if (input.startsWith('node_modules/') && !/^node_modules\/(codemirror\/|js-beautify\/js\/lib\/beautify.js$)/.test(input)) throw Error(input)
}
for (const file of result.outputFiles) {
  fs.writeFileSync(file.path+'.gz', gzipSync(file.contents,{level:9}))
}
