// node serve.js DIR PORT: serves a folder, and index.html for paths that have no file.
const http = require('http'), fs = require('fs'), path = require('path');
const root = path.resolve(process.argv[2] || '.'), TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.ico': 'image/x-icon', '.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.ttf': 'font/ttf', '.woff2': 'font/woff2' };
http.createServer((request, response) => {
  let file = path.join(root, decodeURIComponent(request.url.split('?')[0]));
  if (!file.startsWith(root)) { response.writeHead(403); return response.end(); }
  if (file.endsWith(path.sep)) file += 'index.html';
  if (!fs.existsSync(file) && !path.extname(file)) file = path.join(root, 'index.html');
  return fs.readFile(file, (error, body) => { if (error) { response.writeHead(404); return response.end(); } response.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' }); return response.end(body); });
}).listen(Number(process.argv[3] || 8201), '127.0.0.1');
