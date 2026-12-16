from __future__ import annotations
import cv2, numpy as np

DEFAULT_Q = {
    "blur_min": 60.0,
    "overexposed_max": 0.15,
    "dark_max": 0.45,
    "min_side": 384,
}


def quality(rgb, config=None):
    c = {**DEFAULT_Q, **(config or {})}
    h, w = rgb.shape[:2]
    resized = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    metrics = {
        "blur": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        "overexposed": float((gray >= 250).mean()),
        "dark": float((gray <= 15).mean()),
        "min_side": min(h, w),
    }
    reasons = []
    if metrics["blur"] < c["blur_min"]:
        reasons.append("blur")
    if metrics["overexposed"] > c["overexposed_max"]:
        reasons.append("overexposed")
    if metrics["dark"] > c["dark_max"]:
        reasons.append("too_dark")
    if min(h, w) < c["min_side"]:
        reasons.append("too_small")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "metrics": metrics,
        "status": "provisional_rules",
    }


def ordered_quad(points):
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = p.sum(1)
    d = np.diff(p, axis=1).ravel()
    q = np.array(
        [p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]], np.float32
    )
    if len(np.unique(q, axis=0)) != 4:
        raise ValueError("Degenerate quadrilateral")
    return q


def rectify(rgb, corners=None):
    h, w = rgb.shape[:2]
    if corners is None:
        scale = min(1.0, 1200 / max(h, w))
        small = cv2.resize(rgb, None, fx=scale, fy=scale)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(contour) < small.shape[0] * small.shape[1] * 0.2:
                continue
            approx = cv2.approxPolyDP(
                contour, 0.02 * cv2.arcLength(contour, True), True
            )
            if len(approx) == 4 and cv2.isContourConvex(approx):
                corners = approx.reshape(4, 2) / scale
                break
    if corners is None:
        raise ValueError(
            "No reliable four-corner boundary; recapture or supply manual corners"
        )
    q = ordered_quad(corners)
    if (
        np.any(q[:, 0] < 0)
        or np.any(q[:, 0] >= w)
        or np.any(q[:, 1] < 0)
        or np.any(q[:, 1] >= h)
    ):
        raise ValueError("Corners outside image")
    width = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    height = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if not 1.4 < width / max(height, 1) < 2.8:
        raise ValueError("Unsupported geometry")
    dst = np.array([[0, 0], [999, 0], [999, 499], [0, 499]], np.float32)
    H = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(rgb, H, (1000, 500)), H


def align(rgb, template, size=384):
    """ORB/RANSAC candidate; a failure is NOT an anomaly finding."""
    # Area resampling reduces aliasing of dense printed lines during shrinkage.
    src = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    target = cv2.resize(template, (size, size), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=1500)
    ka, da = orb.detectAndCompute(cv2.cvtColor(src, cv2.COLOR_RGB2GRAY), None)
    kb, db = orb.detectAndCompute(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), None)
    if da is None or db is None:
        raise ValueError("Insufficient regional features")
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [
        a
        for pair in pairs
        if len(pair) == 2
        for a, b in [pair]
        if a.distance < 0.75 * b.distance
    ]
    if len(good) < 12:
        raise ValueError("Insufficient reliable matches")
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    if H is None or mask is None or int(mask.sum()) < 10 or float(mask.mean()) < 0.5:
        raise ValueError("RANSAC alignment failed")
    corners = np.float32(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]]
    ).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(corners, H).reshape(4, 2)
    area = abs(cv2.contourArea(mapped)) / (size * size)
    if (
        not cv2.isContourConvex(mapped)
        or not 0.5 < area < 2
        or np.max(np.abs(mapped - corners.reshape(4, 2))) > size * 0.35
    ):
        raise ValueError("Implausible alignment")
    valid = cv2.warpPerspective(np.ones((size, size), np.uint8), H, (size, size))
    if valid.mean() < 0.8:
        raise ValueError("Insufficient aligned coverage")
    return cv2.warpPerspective(src, H, (size, size)), {
        "inliers": int(mask.sum()),
        "coverage": float(valid.mean()),
    }
