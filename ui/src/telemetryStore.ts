import { useEffect, useState } from 'react';
import type { TelemetrySnapshot } from './types';

let currentTelemetry: TelemetrySnapshot | null = null;
const listeners = new Set<() => void>();

export function setTelemetrySnapshot(next: TelemetrySnapshot | null): void {
  currentTelemetry = next;
  for (const listener of listeners) {
    listener();
  }
}

export function getTelemetrySnapshot(): TelemetrySnapshot | null {
  return currentTelemetry;
}

export function useTelemetry(): TelemetrySnapshot | null {
  const [snap, setSnap] = useState<TelemetrySnapshot | null>(currentTelemetry);
  useEffect(() => {
    const onChange = () => setSnap(currentTelemetry);
    listeners.add(onChange);
    return () => {
      listeners.delete(onChange);
    };
  }, []);
  return snap;
}
