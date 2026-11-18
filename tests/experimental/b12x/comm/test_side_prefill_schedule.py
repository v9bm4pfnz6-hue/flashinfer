import pytest

from flashinfer.experimental.b12x.comm.pcie import side_prefill as side


@pytest.mark.parametrize("ordered", [False, True])
def test_tile_ownership_messages_and_arena(ordered):
    copies, sums, broadcasts, temp, required = side.schedule(ordered)
    assert required == temp + 4 * side.ELEMENTS
    deliveries = [dict() for _ in range(side.WORLD)]
    for rank in range(side.WORLD):
        messages = copies[rank] + [step.send for step in sums[rank] if step.send]
        for msg in messages:
            inbox = deliveries[msg.target]
            assert msg.flag not in inbox
            assert msg.nbytes in (2 * side.ELEMENTS, 4 * side.ELEMENTS)
            inbox[msg.flag] = (msg.offset, msg.offset + msg.nbytes)
    for rank, inbox in enumerate(deliveries):
        intervals = sorted(inbox.values())
        assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
        assert intervals[-1][1] <= temp
        consumed = [f for op in sums[rank] for f in op.flags if f < side.LOCAL_READY]
        assert sorted(consumed) == sorted(inbox)
        owner_tiles = {op.tile for op in sums[rank] if op.send is None}
        assert owner_tiles == {
            tile for tile, owner, _ in broadcasts[rank] if owner
        } == set(range(((rank + 1) % side.WORLD) * 4, ((rank + 1) % side.WORLD) * 4 + 4))
    for tile in range(side.TILES):
        owner = (tile // side.PIECES - 1) % side.WORLD
        reached, pending = set(), [owner]
        bridges = 0
        while pending:
            rank = pending.pop()
            assert rank not in reached
            reached.add(rank)
            t, is_owner, children = broadcasts[rank][tile]
            assert t == tile and is_owner == (rank == owner)
            for child in children:
                bridges += (rank in side.SIDES[0]) != (child in side.SIDES[0])
                pending.append(child)
        assert len(reached) == side.WORLD and bridges == 1
