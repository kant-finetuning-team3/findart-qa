import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** Tailwind CSS 유틸리티 클래스를 충돌 없이 병합한다. */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
