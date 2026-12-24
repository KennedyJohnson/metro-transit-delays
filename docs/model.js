// Evaluates the exported LightGBM models in the browser (port of model/trees.py TreeModel).
// Node layout: [feature, threshold, defaultLeft, missingType(0 None,1 Zero,2 NaN), left, right, value]
function goesLeft(node, x) {
  const [, thr, defLeft, missing] = node;
  if (x == null || Number.isNaN(x)) {
    if (missing === 2) return !!defLeft;
    x = 0;
  }
  if (missing === 1 && Math.abs(x) < 1e-35) return !!defLeft;
  return x <= thr;
}

class TreeModel {
  constructor({ kind, features, trees, calibration } = {}) {
    // A missing download, a truncated file or a pre-export format must fail here, not walk off the
    // end of a node array on the first prediction.
    if (!["binary", "regression"].includes(kind) || !Array.isArray(features) || !features.length
        || !Array.isArray(trees) || !trees.length || trees.some((t) => !Array.isArray(t) || !t.length)) {
      throw new Error("model file is incomplete or from an old format");
    }
    if (calibration != null && (kind !== "binary" || !Number.isFinite(calibration.slope)
        || !Number.isFinite(calibration.intercept) || calibration.slope <= 0)) {
      throw new Error("model file has an invalid calibration");
    }
    this.kind = kind;
    this.features = features;
    this.trees = trees;
    this.slope = calibration?.slope ?? 1;
    this.intercept = calibration?.intercept ?? 0;
  }

  predict(row) {
    const x = this.features.map((f) => (row[f] == null ? NaN : row[f]));
    let score = 0;
    for (const nodes of this.trees) {
      let i = 0;
      while (nodes[i][0] !== -1) i = goesLeft(nodes[i], x[nodes[i][0]]) ? nodes[i][4] : nodes[i][5];
      score += nodes[i][6];
    }
    return this.kind === "binary" ? 1 / (1 + Math.exp(-(this.slope * score + this.intercept))) : score;
  }
}

if (typeof module !== "undefined") module.exports = { TreeModel };
