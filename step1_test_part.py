"""Step 1: does CadQuery build a valid solid on this Mac?

Builds a 40 x 20 x 5 mm plate with two 5 mm through-holes, checks the
solid is valid, prints its volume against the expected value, and
exports it to STL.
"""
import math

import cadquery as cq

W, D, T, HOLE = 40.0, 20.0, 5.0, 5.0

part = (
    cq.Workplane("XY")
    .box(W, D, T)
    .faces(">Z")
    .workplane()
    .pushPoints([(-12, 0), (12, 0)])
    .hole(HOLE)
)

solid = part.val()
expected = W * D * T - 2 * math.pi * (HOLE / 2) ** 2 * T
bb = solid.BoundingBox()

print(f"valid solid : {solid.isValid()}")
print(f"volume      : {solid.Volume():.2f} mm3 (expected {expected:.2f})")
print(f"bounding box: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm")

cq.exporters.export(part, "test_part.stl")
print("exported    : test_part.stl")
