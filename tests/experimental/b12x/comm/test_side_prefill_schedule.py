import pytest

from flashinfer.experimental.b12x.comm.pcie import side_prefill as side


def test_whole_shard_phases_wait_for_the_sender_and_enter_each_leaf_once():
    leaves = ((0, 1), (2, 3), (4, 5), (6, 7), (8,))
    held = [{r} for r in range(side.WORLD)]
    crossings = {r: [0] * len(leaves) for r in range(side.WORLD)}
    for phase in side.prefix_phases():
        arrived = []
        for sender, owner, child in phase:
            assert owner in held[sender] and owner not in held[child]
            arrived.append((child, owner))
            for i, leaf in enumerate(leaves):
                if child in leaf and sender not in leaf:
                    crossings[owner][i] += 1
        assert len(set(arrived)) == len(arrived)
        for child, owner in arrived:
            held[child].add(owner)
    assert all(len(owners) == side.WORLD for owners in held)
    for owner, counts in crossings.items():
        assert counts == [int(owner not in leaf) for leaf in leaves]


def test_kimi_pushed_pairs_issue_one_sender_per_receiver():
    from b12x.comm.pcie._dcp_a2a_cute import _AllGatherPairLaunch, _pair_launcher_key

    routes = [_AllGatherPairLaunch(9, r, 512, True, True, True, side_entry=True)._push_peers for r in range(9)]
    for r, peers in enumerate(routes):
        assert set(peers) == set(range(9)) - {r}
    for targets in zip(*routes, strict=True):
        assert set(targets) == set(range(9))
        assert sum(targets[r] in side.SIDES[1] for r in side.SIDES[0]) in (2, 3)
    flat = _AllGatherPairLaunch(9, 4, 512, True, True, True)
    assert flat._push_peers == tuple(r for r in range(9) if r != 4) and not flat._pair_acquire
    assert _pair_launcher_key(9, 4, 512, True, True, True)[-1] == "push"
    assert _pair_launcher_key(9, 4, 512, True, True, True, side_entry=True)[-1] != "push"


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
