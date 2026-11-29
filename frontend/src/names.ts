// Friendly names for the product folders in the VisA dataset.
const NAMES: Record<string, string> = {
  candle: "Candles",
  capsules: "Capsules",
  cashew: "Cashews",
  chewinggum: "Chewing gum",
  fryum: "Fryums",
  macaroni1: "Macaroni 1",
  macaroni2: "Macaroni 2",
  pcb1: "Circuit board 1",
  pcb2: "Circuit board 2",
  pcb3: "Circuit board 3",
  pcb4: "Circuit board 4",
  pipe_fryum: "Pipe fryums",
};

export function productName(category: string): string {
  return NAMES[category.toLowerCase()] ?? category.replace(/_/g, " ");
}

export function percent(value: number | null | undefined): string {
  return value == null ? "n/a" : `${(value * 100).toFixed(1)}%`;
}
