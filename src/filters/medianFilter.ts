import { xMedian } from 'ml-spectra-processing';

import { Image } from '../Image.ts';
import { getDefaultColor } from '../utils/getDefaultColor.ts';
import type { BorderType } from '../utils/interpolateBorder.ts';
import { getBorderInterpolation } from '../utils/interpolateBorder.ts';
import checkProcessable from '../utils/validators/checkProcessable.ts';

export interface MedianFilterOptions {
  /**
   * Type of border algorithm to interpolate from.
   * @default `'reflect101'`
   */
  borderType?: BorderType;
  /**
   * Value of border.
   */
  borderValue?: number | number[];
  /**
   * The radius of the cell to extract median value from. Must be odd.
   *  @default `3`
   */
  cellSize?: number;
}

/**
 * Generic median filter: for every pixel gather the cell window through the
 * configured border interpolation and take the median with `xMedian`.
 *
 * This is the original reference implementation. It is kept as the fallback for
 * every configuration the specialized kernel does not cover, and it is the
 * byte-for-byte oracle for the fast path.
 * @param image - Image to be filtered.
 * @param options - MedianFilterOptions
 * @returns Image after median filter.
 */
export function medianFilterGeneric(
  image: Image,
  options: MedianFilterOptions = {},
): Image {
  const {
    cellSize = 3,
    borderType = 'reflect101',
    borderValue = getDefaultColor(image),
  } = options;

  checkProcessable(image, {
    bitDepth: [8, 16],
  });

  if (cellSize < 1) {
    throw new RangeError(
      `Invalid property "cellSize". Must be greater than 0. Received ${cellSize}.`,
    );
  }

  if (cellSize % 2 === 0) {
    throw new RangeError(
      `Invalid property "cellSize". Must be an odd number. Received ${cellSize}.`,
    );
  }

  const interpolateBorder = getBorderInterpolation(borderType, borderValue);

  const newImage = Image.createFrom(image);
  const size = cellSize ** 2;
  const cellValues = new Uint16Array(size);

  const halfCellSize = (cellSize - 1) / 2;

  for (let channel = 0; channel < image.channels; channel++) {
    for (let row = 0; row < image.height; row++) {
      for (let column = 0; column < image.width; column++) {
        let n = 0;
        for (let cellRow = -halfCellSize; cellRow <= halfCellSize; cellRow++) {
          for (
            let cellColumn = -halfCellSize;
            cellColumn <= halfCellSize;
            cellColumn++
          ) {
            cellValues[n++] = interpolateBorder(
              column + cellColumn,
              row + cellRow,
              channel,
              image,
            );
          }
        }
        newImage.setValue(column, row, channel, xMedian(cellValues));
      }
    }
  }
  return newImage;
}

/**
 * Specialized kernel for the grain plate configuration: 8-bit single-channel
 * GREY image, `cellSize: 3` and the `reflect101` border rule.
 *
 * For a half-cell of one the reflect101 coordinate mapping is, for a point
 * `p` inside a length `L` axis:
 * - `p` itself when `0 <= p < L`;
 * - `-p` when `p < 0` (so the outside offset `-1` lands on index `1`);
 * - `2*L - 2 - p` when `p >= L` (so offset `+1` past the last index lands on
 *   `L - 2`).
 *
 * Evaluating that mapping directly on the typed arrays and taking the median
 * of the nine window values with an unrolled sorting network (the fifth
 * sorted value) produces exactly the same bytes as
 * {@link medianFilterGeneric}.
 * @param image - 8-bit single-channel GREY image to filter.
 * @returns New image with the 3x3 reflect101 median applied.
 */
function medianFilterGrey8Reflect101Cell3(image: Image): Image {
  const width = image.width;
  const height = image.height;
  const source = image.getRawImage().data as Uint8Array;

  const newImage = Image.createFrom(image);
  const target = newImage.getRawImage().data as Uint8Array;

  for (let row = 0; row < height; row++) {
    // Mapped source rows for offsets -1, 0, +1 along the vertical axis.
    const rowTop = row === 0 ? 1 : row - 1;
    const rowCenter = row;
    const rowBottom = row === height - 1 ? height - 2 : row + 1;
    const topBase = rowTop * width;
    const centerBase = rowCenter * width;
    const bottomBase = rowBottom * width;

    for (let column = 0; column < width; column++) {
      // Mapped source columns for offsets -1, 0, +1 along the horizontal axis.
      const columnLeft = column === 0 ? 1 : column - 1;
      const columnCenter = column;
      const columnRight = column === width - 1 ? width - 2 : column + 1;

      // Gather the nine window values as scalars (window order is irrelevant
      // because the network below sorts them).
      let v0 = source[topBase + columnLeft];
      let v1 = source[topBase + columnCenter];
      let v2 = source[topBase + columnRight];
      let v3 = source[centerBase + columnLeft];
      let v4 = source[centerBase + columnCenter];
      let v5 = source[centerBase + columnRight];
      let v6 = source[bottomBase + columnLeft];
      let v7 = source[bottomBase + columnCenter];
      let v8 = source[bottomBase + columnRight];

      // Unrolled insertion sorting network (36 compare-exchanges). It sorts the
      // nine values ascending; the median is v4. The network was verified
      // against a reference sort over all 9! permutations and millions of
      // random byte tuples.
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }
      if (v1 > v2) {
        const t = v1;
        v1 = v2;
        v2 = t;
      }
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }
      if (v2 > v3) {
        const t = v2;
        v2 = v3;
        v3 = t;
      }
      if (v1 > v2) {
        const t = v1;
        v1 = v2;
        v2 = t;
      }
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }
      if (v3 > v4) {
        const t = v3;
        v3 = v4;
        v4 = t;
      }
      if (v2 > v3) {
        const t = v2;
        v2 = v3;
        v3 = t;
      }
      if (v1 > v2) {
        const t = v1;
        v1 = v2;
        v2 = t;
      }
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }
      if (v4 > v5) {
        const t = v4;
        v4 = v5;
        v5 = t;
      }
      if (v3 > v4) {
        const t = v3;
        v3 = v4;
        v4 = t;
      }
      if (v2 > v3) {
        const t = v2;
        v2 = v3;
        v3 = t;
      }
      if (v1 > v2) {
        const t = v1;
        v1 = v2;
        v2 = t;
      }
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }
      if (v5 > v6) {
        const t = v5;
        v5 = v6;
        v6 = t;
      }
      if (v4 > v5) {
        const t = v4;
        v4 = v5;
        v5 = t;
      }
      if (v3 > v4) {
        const t = v3;
        v3 = v4;
        v4 = t;
      }
      if (v2 > v3) {
        const t = v2;
        v2 = v3;
        v3 = t;
      }
      if (v1 > v2) {
        const t = v1;
        v1 = v2;
        v2 = t;
      }
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }
      if (v6 > v7) {
        const t = v6;
        v6 = v7;
        v7 = t;
      }
      if (v5 > v6) {
        const t = v5;
        v5 = v6;
        v6 = t;
      }
      if (v4 > v5) {
        const t = v4;
        v4 = v5;
        v5 = t;
      }
      if (v3 > v4) {
        const t = v3;
        v3 = v4;
        v4 = t;
      }
      if (v2 > v3) {
        const t = v2;
        v2 = v3;
        v3 = t;
      }
      if (v1 > v2) {
        const t = v1;
        v1 = v2;
        v2 = t;
      }
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }
      if (v7 > v8) {
        const t = v7;
        v7 = v8;
        v8 = t;
      }
      if (v6 > v7) {
        const t = v6;
        v6 = v7;
        v7 = t;
      }
      if (v5 > v6) {
        const t = v5;
        v5 = v6;
        v6 = t;
      }
      if (v4 > v5) {
        const t = v4;
        v4 = v5;
        v5 = t;
      }
      if (v3 > v4) {
        const t = v3;
        v3 = v4;
        v4 = t;
      }
      if (v2 > v3) {
        const t = v2;
        v2 = v3;
        v3 = t;
      }
      if (v1 > v2) {
        const t = v1;
        v1 = v2;
        v2 = t;
      }
      if (v0 > v1) {
        const t = v0;
        v0 = v1;
        v1 = t;
      }

      target[centerBase + column] = v4;
    }
  }

  return newImage;
}

/**
 * Calculate a new image that replaces all pixel values by the median of neighbouring pixels.
 * @param image - Image to be filtered.
 * @param options - MedianFilterOptions
 * @returns Image after median filter.
 */
export function medianFilter(image: Image, options: MedianFilterOptions = {}) {
  const { cellSize = 3, borderType = 'reflect101' } = options;

  checkProcessable(image, {
    bitDepth: [8, 16],
  });

  if (cellSize < 1) {
    throw new RangeError(
      `Invalid property "cellSize". Must be greater than 0. Received ${cellSize}.`,
    );
  }

  if (cellSize % 2 === 0) {
    throw new RangeError(
      `Invalid property "cellSize". Must be an odd number. Received ${cellSize}.`,
    );
  }

  if (
    cellSize === 3 &&
    borderType === 'reflect101' &&
    image.bitDepth === 8 &&
    image.channels === 1 &&
    image.width >= 2 &&
    image.height >= 2
  ) {
    return medianFilterGrey8Reflect101Cell3(image);
  }

  return medianFilterGeneric(image, options);
}
