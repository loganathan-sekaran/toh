// Saving a backup as a file and reading one back, in a web page: a download, and a file chosen by hand.
export async function saveFile(name, text) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  link.download = name;
  link.click();
  return true;
}
export function pickFile() {
  return new Promise((done) => {
    const input = document.createElement('input');
    input.type = 'file'; input.accept = '.json,application/json';
    input.onchange = () => { const file = input.files && input.files[0]; if (!file) { done(null); return; } file.text().then(done, () => done(null)); };
    input.oncancel = () => done(null);
    input.click();
  });
}
