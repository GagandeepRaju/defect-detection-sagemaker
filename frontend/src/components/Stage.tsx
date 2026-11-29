import { useEffect, useRef, useState, type DragEvent } from "react";

interface Props {
  imageUrl: string | null;
  heatmap: number[][] | null;
  showHeat: boolean;
  checking: boolean;
  disabled: boolean;
  onFile: (file: File) => void;
}

/** Paints the model's coarse grid; the browser smooths it when it is stretched over the photo. */
function paint(canvas: HTMLCanvasElement, grid: number[][]) {
  const rows = grid.length;
  const cols = grid[0]?.length ?? 0;
  canvas.width = cols;
  canvas.height = rows;
  const context = canvas.getContext("2d");
  if (!context || !cols) return;
  const pixels = context.createImageData(cols, rows);
  grid.forEach((row, y) =>
    row.forEach((value, x) => {
      const v = Math.max(0, Math.min(1, value));
      const i = (y * cols + x) * 4;
      pixels.data[i] = 255; // red through orange to yellow as the value rises
      pixels.data[i + 1] = Math.round(40 + 190 * v);
      pixels.data[i + 2] = 30;
      pixels.data[i + 3] = Math.round(215 * Math.pow(v, 1.6));
    }),
  );
  context.putImageData(pixels, 0, 0);
}

export default function Stage({ imageUrl, heatmap, showHeat, checking, disabled, onFile }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (canvas.current && heatmap) paint(canvas.current, heatmap);
  }, [heatmap]);

  function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file && !disabled) onFile(file);
  }

  return (
    <div
      className={`stage${dragging ? " is-dragging" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={drop}
    >
      {imageUrl ? (
        <div className="stage-photo">
          <img src={imageUrl} alt="The product photo being checked" />
          {heatmap && (
            <canvas ref={canvas} className={`heat${showHeat ? "" : " is-hidden"}`} aria-hidden="true" />
          )}
          {checking && <div className="scan" aria-hidden="true" />}
        </div>
      ) : (
        <div className="stage-empty">
          <p className="stage-empty-title">Put a product on the bench</p>
          <p>Drop a photo here, choose one from your device, or pick a sample below.</p>
        </div>
      )}

      <div className="stage-actions">
        <input
          ref={picker}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          hidden
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) onFile(file);
            event.target.value = "";
          }}
        />
        <button type="button" className="button" disabled={disabled} onClick={() => picker.current?.click()}>
          {imageUrl ? "Check another photo" : "Choose a photo"}
        </button>
      </div>
    </div>
  );
}
