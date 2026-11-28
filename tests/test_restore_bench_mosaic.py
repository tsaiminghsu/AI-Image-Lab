"""restore_bench --mosaic: the pixelated square is the bench's own, in the middle of a clean picture."""

import restore_bench as rb


def test_the_square_is_centred_and_fits_every_block_size():
    left, top, side = rb.mosaic_box(1280, 720)
    assert side == rb.MOSAIC_SIDE and (left, top) == ((1280 - side) // 2, (720 - side) // 2)
    assert all(side % block == 0 for block in rb.MOSAIC_BLOCKS)


def test_a_small_picture_gets_a_smaller_square():
    left, top, side = rb.mosaic_box(100, 300)
    assert side == 96 and left >= 0 and top >= 0
