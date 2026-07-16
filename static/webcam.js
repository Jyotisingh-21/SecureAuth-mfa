async function startWebcam(videoEl) {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 400, height: 300 } });
    videoEl.srcObject = stream;
    await videoEl.play();
    return stream;
  } catch (err) {
    throw new Error("Could not access webcam: " + err.message);
  }
}

function captureFrame(videoEl, canvasEl) {
  const ctx = canvasEl.getContext("2d");
  canvasEl.width = videoEl.videoWidth;
  canvasEl.height = videoEl.videoHeight;
  ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
  return canvasEl.toDataURL("image/jpeg", 0.9);
}

function stopWebcam(stream) {
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }
}


function captureBurst(videoEl, canvasEl, durationMs = 3000, intervalMs = 200, onProgress = null) {
  return new Promise((resolve) => {
    const frames = [];
    const totalFrames = Math.floor(durationMs / intervalMs);

    const timer = setInterval(() => {
      frames.push(captureFrame(videoEl, canvasEl));
      if (onProgress) onProgress(frames.length, totalFrames);

      if (frames.length >= totalFrames) {
        clearInterval(timer);
        resolve(frames);
      }
    }, intervalMs);
  });
}