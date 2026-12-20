const canvas = document.getElementById('drawing');
const ctx = canvas.getContext('2d');
const digit = document.getElementById('digit');
const status = document.getElementById('status');
const predict = document.getElementById('predict');
let drawing = false, hasInk = false, revision = 0;
function clearCanvas() {
  revision++;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  hasInk = false; digit.textContent = '—';
  status.textContent = 'Waiting for your drawing';
}
clearCanvas();
function point(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];
}
canvas.addEventListener('pointerdown', e => {
  if (drawing || e.button !== 0) return;
  canvas.setPointerCapture(e.pointerId); drawing = true; hasInk = true; revision++;
  digit.textContent = '—'; status.textContent = 'Ready to predict';
  const [x,y] = point(e);
  ctx.strokeStyle = '#fff'; ctx.fillStyle = '#fff'; ctx.lineWidth = 18; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.beginPath(); ctx.arc(x,y,9,0,Math.PI*2); ctx.fill();
  ctx.beginPath(); ctx.moveTo(x,y);
});
canvas.addEventListener('pointermove', e => { if (!drawing || !canvas.hasPointerCapture(e.pointerId)) return; ctx.lineTo(...point(e)); ctx.stroke(); });
for (const event of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(event,()=>{drawing=false;});
document.getElementById('clear').addEventListener('click',clearCanvas);
predict.addEventListener('click', async () => {
  if (!hasInk) { status.textContent = 'Draw a digit first.'; return; }
  const submittedRevision = revision;
  predict.disabled = true; digit.textContent = '—'; status.textContent = 'Recognizing…';
  try {
    // Your Flask backend must implement POST /predict.
    const response = await fetch('/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:canvas.toDataURL('image/png')})});
    if (!response.ok) throw new Error('Prediction endpoint unavailable');
    const data = await response.json();
    if (!Number.isInteger(data.prediction) || data.prediction < 0 || data.prediction > 9) throw new Error('Invalid prediction');
    if (revision === submittedRevision) {digit.textContent = data.prediction; status.textContent = 'Digit recognized';}
  } catch (error) {
    if (revision === submittedRevision) status.textContent = 'Prediction unavailable. Check your Flask backend.';
  } finally {predict.disabled = false;}
});
