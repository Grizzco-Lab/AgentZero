"""The climbs and jumps of the experts on Gone Fission Hydroplant and Bonerattle Arena at high tide, seen by eye, frame by frame.
x right, z down, y up, the game's units. climbs.py makes the pages and the bot's files of them.

A spot: key, move (climb, jump, drop, step), title, trick, why, ways [(from, to)] with each end (x, y, z), camera yaw a way,
wall (the strip one swims up), badge (its number's place on the map), sure, seen (moments of this move seen in all), note.
A clip: video, leaves the ground (or enters the wall), stands again, what for, way (index).
"""

V = dict(r="reW-AVIQ_Zg", Z="ZZcV5bBeOc0", s="8xXx-Fwy_vw", u="1_vU1a0dwgI", K="KiDx4xuSers", O="oOIJ63A69rE", k="knsO-gsEpJY", M="MM-RXebbH0A")

SCREEN = {("O", 12095.0): 17, ("K", 3286.9): 99, ("k", 2125.0): 99, ("O", 10923.3): 77, ("M", 5550.7): 96, ("O", 11264.4): 64, ("k", 5412.3): 3, ("K", 7485.0): 99, ("K", 7485.9): 98,
          ("O", 13875.15): 85, ("M", 5672.55): 95, ("O", 13911.3): 49, ("K", 4131.4): 92, ("K", 6622.9): 26, ("K", 11494.15): 22, ("Z", 5803.6): 89, ("u", 2799.5): 81, ("s", 3767.2): 3,
          ("u", 5623.7): 40, ("Z", 5821.3): 71, ("u", 3534.0): 12, ("r", 3145.5): 9, ("r", 2512.0): 98, ("Z", 251.6): 85, ("Z", 374.5): 83, ("Z", 14993.15): 47, ("Z", 15030.65): 9,
          ("r", 4066.75): 91, ("u", 7740.4): 57, ("Z", 5110.6): 58, ("u", 2815.55): 65, ("s", 3698.2): 72, ("s", 2290.7): 98}
"""Seconds left as the video's own clock shows them; elsewhere the catalog's wave end, which is off by up to 4."""

DENT = [
    dict(key="north_wall_east", move="climb", title="北墙右段，从蛋筐直接游上北平台", trick="入筐后朝北游向墙，不停，贴着墙一路游到顶",
         why="下一批蛋在北平台上时，从蛋筐走斜坡要绕一大圈，这面墙正对着蛋筐，入筐以后一转身就能上去。水坑右边这段墙要一直涂着，一直涂到墙顶那条边。",
         ways=[((5.5, 7.5, 32.8), (5.5, 12.0, 30.0))], camera=[180], wall=dict(x=[3, 12], z=31.3, foot_y=7.5, top_y=12.0), badge=(9.2, 28.2), sure="good", seen=13, note="cases at x 4 to 9.5",
         clips=[("O", 12095.0, 12095.6, "刚入筐，剩十几秒，直接上去拿下一批蛋"), ("K", 4633.0, 4633.7, "入筐后马上回北平台"), ("K", 2207.8, 2208.4, "入筐后上去打柱鱼")]),
    dict(key="north_wall_west", move="climb", title="北墙左段，开局抢上北平台", trick="从水坑左边贴墙游上去，靠左也可以先上斜坡，墙就矮一截",
         why="开局第一个头目在北边时，这样上去最快。平时也用来躲开挤在水坑口的鲑鱼：往墙上一游，它们就够不到，人已经在高处开枪了。",
         ways=[((-5.5, 7.5, 32.8), (-5.5, 12.0, 30.0))], camera=[180], wall=dict(x=[-14, -3], z=31.3, foot_y=7.5, top_y=12.0), badge=(-9.0, 28.2), sure="good", seen=5, note="the ramp west of x -7.5 raises the foot to 8 to 10: at x -9 one climbs less",
         clips=[("K", 3286.9, 3287.5, "开局第一秒就上"), ("k", 2125.0, 2125.75, "开局上去打锅盖鱼"), ("O", 10923.3, 10924.05, "躲开水坑边的大家伙，上去就打柱鱼")]),
    dict(key="east_wall_north", move="climb", title="东墙北头，入筐后上东平台", trick="从蛋筐往右上方游，贴着墙角那一段上去",
         why="入筐以后，头目常常在东边或北边。从这里上去，站到高处就能往下打，也不用从南边绕。这一段墙比北墙矮一点。",
         ways=[((10.5, 7.5, 35.0), (13.5, 11.0, 35.0))], camera=[100], wall=dict(x=12.0, z=[32, 37], foot_y=7.5, top_y=11.0), badge=(16.6, 35.0), sure="good", seen=4, note="top 11.8 at z 32 down to 10.5 at z 36",
         clips=[("M", 360.4, 361.15, "上去从高处打头目"), ("O", 13945.3, 13945.9, "入筐后上去"), ("M", 5550.7, 5551.4, "开局几秒，去东边迎头目")]),
    dict(key="east_wall_middle", move="climb", title="东墙中段，被追时翻上东平台", trick="贴着东墙游，回头看一眼，再侧着翻上去",
         why="蛇鱼或一群小怪追过来时，低处没有地方躲。这段墙只有北墙的三分之二高，半秒就能翻上去，再从它们背后跳回来。镜头大多朝北看着追来的一边，人往右翻。",
         ways=[((10.5, 7.5, 44.0), (13.5, 10.5, 43.0))], camera=[170], wall=dict(x=12.0, z=[38, 48], foot_y=7.5, top_y=10.5), badge=(16.6, 43.6), sure="good", seen=9, note="the camera looks north along the wall (140 to 200), not at it",
         clips=[("O", 3019.4, 3019.9, "被蛇鱼和小怪追，翻上去绕到它们后面"), ("O", 94.0, 94.4, "同样是躲蛇鱼"), ("O", 12942.1, 12942.65, "上去捡一排蛋")]),
    dict(key="west_wall", move="climb", title="西平台的墙角，从低处翻上去", trick="在蛋筐左边贴墙游上去，墙不高，游一下就到",
         why="西平台上的蛋不少，从这个角上去离蛋筐最近。最后几秒站在上面还能直接往蛋筐扔蛋。接着往北跳就是下一处。",
         ways=[((-6.0, 7.5, 45.0), (-9.0, 10.5, 45.0))], camera=[270], wall=dict(x=-7.5, z=[43.5, 47], foot_y=7.5, top_y=10.5), badge=(-9.4, 48.6), sure="good", seen=7, note=None,
         clips=[("K", 7485.0, 7485.65, "开局上西平台，紧接着跳过水去西北台"), ("O", 11264.4, 11264.9, "躲开大家伙，上到蛋堆里"), ("k", 5412.3, 5412.95, "最后三秒，上去往蛋筐扔蛋")]),
    dict(key="west_gap", move="jump", title="西平台和西北台之间，跳过水面", trick="游到平台边再起跳，不到边不跳，两边一样高",
         why="两个平台隔着水，走陆地要回到蛋筐旁边再上斜坡。游着起跳刚好能过去。高手多半在小怪或蛇鱼逼近时这样跳，它们要绕路，人已经到了对面的蛋旁边。",
         ways=[((-12.5, 10.5, 44.0), (-13.0, 10.0, 36.8)), ((-15.5, 10.5, 37.0), (-14.0, 10.5, 44.3))], camera=[190, 10], badge=(-18.6, 40.6), sure="good", seen=4, gap=dict(x=[-21, -11], z=[37.5, 43.5], wide=6.0), note="between x -14 and -11 the low deck (7.5) is under the gap, west of -14 it is water",
         clips=[("K", 7485.9, 7486.4, "往北，开局赶去西北台", 0), ("O", 13875.15, 13875.7, "往北，躲开三只小怪", 0), ("M", 5672.55, 5673.1, "往南，躲蛇鱼和炸弹鱼", 1), ("O", 13911.3, 13911.85, "往南，躲开蛇鱼，去蛋和队友那边", 1)]),
    dict(key="pit", move="jump", title="北平台中间，跳过出怪的水坑", trick="从左边游到坑边，朝东南跳过去",
         why="水坑把北平台切成两半，绕铁网桥要多走一段。直接跳过去，能赶上对面的蛋，也能避开蛋筐前面那一堆。掉下去就是水，所以落点前面也要有自己的墨，落地能接着游。",
         ways=[((-4.0, 12.6, 23.5), (4.5, 12.0, 27.0))], camera=[50], badge=(0.0, 28.6), sure="fair", seen=3, gap=dict(x=[-3, 3], z=[21, 31], wide=6.0), note="all three by one player; the place along the pit is off by 1 to 2; K 11494 partly along the grate's edge",
         clips=[("K", 4131.4, 4132.0, "直奔对面的蛋"), ("K", 6622.9, 6623.5, "蛋筐前面挤满了，从高处绕过去"), ("K", 11494.15, 11494.75, "贴着铁网边跳过去")]),
    dict(key="grate_bridge", move="jump", title="最北边的铁网桥，一跳而过", trick="在铁网前起跳，落到对面的墨里接着游",
         why="铁网涂不上墨，踩上去只能走。看到的几次，高手都是在边上游着起跳，一下跳过整片铁网，速度不断。它和水坑一样宽，正好先在这里练熟。万一跳短了，马上变回人站在网上，鱿鱼的样子会从网眼漏下去。",
         ways=[((-4.0, 13.5, 18.0), (3.8, 13.5, 18.0)), ((4.0, 13.5, 18.0), (-3.8, 13.5, 18.0))], camera=[90, 270], badge=(0.0, 14.9), sure="good", seen=9, gap=dict(x=[-3, 3], z=[15, 21], wide=6.0), note="a grate: no ink on it, but one can stand on it as a person",
         clips=[("M", 3284.5, 3285.0, "往东换边", 0), ("O", 13890.3, 13890.8, "往西换边", 1)]),
]

RAIL = [
    dict(key="tower_west", move="climb", title="中央高台西墙，带蛋上筐", trick="手里拿着蛋，从西低台正对着墙游过去，贴墙一路到顶",
         why="蛋筐在高台顶上，每一颗蛋都要运上去。这面墙正对着西低台，所以高手用得最多，几乎每次手里都有蛋。墙要一直涂到顶上那条边，上去以后往前几步就能入筐。",
         ways=[((-9.5, 7.5, 1.0), (-6.5, 13.0, 1.0))], camera=[90], wall=dict(x=-8.0, z=[-1, 4], foot_y=7.5, top_y=13.0), badge=(-4.6, 1.6), egg="yes", sure="good", seen=17, note=None,
         clips=[("Z", 7722.8, 7723.5, "带蛋去入筐"), ("Z", 5803.6, 5804.4, "带蛋去入筐"), ("r", 2233.7, 2234.5, "带蛋去入筐")]),
    dict(key="tower_southwest", move="climb", title="高台西南的斜墙，带蛋上筐", trick="蛋在西南边时，走木板斜面这一段，不必绕到正西",
         why="从南边或西南边过来，这块斜墙正好迎面。头目站在旁边时也能马上离开地面。墙高和西墙一样，要一口气游完。",
         ways=[((-8.0, 7.5, 8.0), (-5.6, 13.0, 5.6))], camera=[135], wall=dict(x=[-8, -5.5], z=[5.5, 8], foot_y=7.5, top_y=13.0), badge=(-3.4, 5.0), egg="yes", sure="good", seen=6, note="planks",
         clips=[("u", 3494.6, 3495.4, "打完头目，带蛋上去"), ("u", 2799.5, 2800.2, "头目就在旁边，带蛋脱身"), ("r", 4746.4, 4747.2, "带蛋上去")]),
    dict(key="tower_south", move="climb", title="高台南墙，从南低台送蛋", trick="从南边正对着墙游过去，贴墙到顶",
         why="从南边的平台捡了蛋，直着往北就到。最后几秒也来得及，从墙脚到墙顶不到一秒。",
         ways=[((-2.5, 7.5, 9.5), (-2.5, 13.0, 6.5))], camera=[180], wall=dict(x=[-5.5, 2], z=8.0, foot_y=7.5, top_y=13.0), badge=(0.6, 5.0), egg="yes", sure="good", seen=4, note=None,
         clips=[("s", 3767.2, 3767.9, "最后三秒，把最后一颗送进筐"), ("u", 5623.7, 5624.35, "带蛋去入筐"), ("Z", 5821.3, 5822.1, "带蛋去入筐")]),
    dict(key="tower_north", move="climb", title="高台北墙，从北低台送蛋", trick="从北边游过来贴墙上去，铁网路在右边",
         why="从北低台回来就走这里。冲过墙顶时会顺势飞起来一点，有一次就在空中直接开枪。大胖鱼追到墙脚时，也有人这样甩开它。",
         ways=[((1.0, 7.5, -9.5), (1.0, 13.0, -6.5))], camera=[0], wall=dict(x=[-2, 5.5], z=-8.0, foot_y=7.5, top_y=13.0), badge=(1.4, -4.4), egg="yes", sure="good", seen=4, note="one at the west end, by the north road's grate",
         clips=[("u", 3534.0, 3534.65, "带蛋去入筐"), ("u", 2833.2, 2833.7, "从最西头，铁网路旁边上去"), ("r", 3145.5, 3146.1, "最后几秒，冲过墙顶在空中开枪")]),
    dict(key="tower_northeast", move="climb", title="高台东北的斜墙，带蛋上筐", trick="左边就是水，贴着木板斜面往上游",
         why="从东北边过来，这块斜墙最近。左边没有落脚的地方，所以要对准了再上，不要边爬边往左偏。",
         ways=[((8.0, 7.5, -8.0), (5.6, 13.0, -5.6))], camera=[315], wall=dict(x=[5.5, 8], z=[-8, -5.5], foot_y=7.5, top_y=13.0), badge=(4.4, -2.2), egg="yes", sure="good", seen=6, note="planks; water east of the tower from z -4.5 on",
         clips=[("r", 1533.5, 1534.15, "带蛋去入筐"), ("r", 3989.0, 3989.65, "带蛋去入筐"), ("r", 2512.0, 2512.7, "开局回高台")]),
    dict(key="south_road_east", move="climb", title="南铁网路的东面，靠高台那一头", trick="贴着铁网路的侧墙游上去，上去就是高台东南角",
         why="蛋在东南平台时，这里比绕到南墙近。墙比高台还高一点，右边是水，水里常有鱼等着，所以只在涂好了的时候走。",
         ways=[((9.5, 7.5, 9.5), (6.5, 14.0, 7.5))], camera=[228], wall=dict(x=8.0, z=[7.5, 11], foot_y=7.5, top_y=14.0), badge=(11.6, 6.6), egg="yes", sure="weak", seen=1, note="one clip; the side of the road by reasoning (grate on the left, the tower ahead, water on the right)",
         clips=[("Z", 251.6, 252.5, "带蛋去入筐，右边水里有锅盖鱼")]),
    dict(key="under_north_road", move="jump", title="北铁网路底下，跳过水面", trick="从铁网路底下穿过去，游到台边再起跳，图上虚线是藏在铁网下面的台边",
         why="西北低台上的蛋，从上面要绕整条北路。从底下跳，不到一秒就到。去的时候斜坡的侧墙在右手边，回来在左手边，照着它对方向。带着蛋也跳得过去，落地接着就是高台北墙。",
         ways=[((-5.5, 7.5, -19.0), (-13.5, 7.5, -17.0)), ((-13.0, 7.5, -16.5), (-5.8, 7.5, -18.5))], camera=[268, 95], badge=(-9.4, -21.4), sure="good", seen=3, gap=dict(x=[-12.5, -6.5], z=[-24, -17.5], wide=6.0), under=True,
         note="the grate (14.0) is over it; the north deck reaches under it to x -6.5 only for z -24 to -17.5 (south of that to x -3); all three by one player",
         clips=[("Z", 374.5, 375.2, "往西，去捡西北低台上的蛋", 0), ("Z", 14993.15, 14993.85, "往西，去追拾蛋鱼和地上的蛋", 0), ("Z", 15030.65, 15031.35, "往东，带着蛋回来，最后九秒", 1)]),
    dict(key="tower_to_west", move="drop", title="从高台往西跳到西平台", trick="入筐后游到西边，跑满速度再跳，落地用墨接住",
         why="入筐后不顺着墙滑下去，而是远远跳出去，一下就到西平台北边。柱鱼立在北边水里、蛇鱼在低台上转的时候，人直接落在它们旁边，省掉下墙再游过去的时间。",
         ways=[((-7.5, 13.0, 0.0), (-17.0, 7.5, -0.5))], camera=[280], badge=(-13.0, -3.4), egg="no", sure="good", seen=8, note="drops 5.5; ends between x -15 and -19, on the deck or its step (7.5 to 9)",
         clips=[("r", 4066.75, 4067.6, "刚入筐，去打柱鱼和蛇鱼"), ("u", 7740.4, 7741.0, "去捡蛋、打头目"), ("Z", 5110.6, 5111.3, "去打柱鱼")]),
    dict(key="tower_to_north", move="drop", title="从高台跳到北低台的蛋堆", trick="从高台北边朝东北跳下去，落点就在蛋旁边",
         why="入筐以后，下一颗蛋在北低台时这样去。看准蛋再跳，落地的同时就能捡到。",
         ways=[((2.5, 13.0, -7.5), (8.0, 7.5, -13.0))], camera=[140], badge=(9.6, -15.6), egg="no", sure="good", seen=2, note="drops 5.5",
         clips=[("u", 2815.55, 2816.2, "刚入筐，去拿下一颗"), ("s", 3698.2, 3698.9, "落地就捡到蛋")]),
    dict(key="west_step", move="step", title="西平台的矮台阶", trick="游到台阶前起跳，跳上去继续游，不停下来爬",
         why="这个台阶一跳就够。开局往西去迎柱鱼时，高手都是游着跳上去，不丢速度。",
         ways=[((-18.0, 7.5, 14.0), (-18.0, 9.0, 11.5)), ((-19.0, 7.8, -1.0), (-23.0, 9.0, -1.0))], camera=[180, 270], badge=(-22.0, 14.4), sure="good", seen=3, note="1.5 high; near z -1 it is a slope between x -18.5 and -21.5",
         clips=[("s", 2290.7, 2291.1, "开局，从南边上去", 0), ("r", 2209.9, None, "开局往西，去打柱鱼", 1), ("r", 2216.6, None, "同样往西", 1)]),
]

STAGES = {
    "Cop_Shakedent": dict(
        zh="麦年海洋发电所", basket=(2.5, 40.0), en="Gone Fission Hydroplant", spots=DENT, waves=65, jumps=1451, seen_waves=26, seen_jumps=683, view=(-23, 13, 46.5, 40),
        labels=[(-15.5, 19.2, "北平台"), (15.5, 26.4, "北平台"), (0, 23.0, "水坑"), (-16.6, 34.2, "西北台"), (-16.4, 51.6, "西平台"), (18.4, 39.6, "东平台"), (5.6, 48.0, "低处"), (0, 18.6, "铁网")],
        lead="满潮时，蛋筐在低处，四周都是高台，所以一直在爬墙。图上是高手常爬的五面墙和三处跳跃。想练的话，先练 1 号和 4 号，用得最多；跳跃先在 8 号的铁网上练，再去跳 7 号的水坑。",
        players="Azu、神人87、*tasu7ちゃんねる* 和新月"),
    "Cop_Shakerail": dict(
        zh="鲑鱼心脏斗技场", basket=(0.0, 0.0), en="Bonerattle Arena", spots=RAIL, waves=56, jumps=1294, seen_waves=21, seen_jumps=535, view=(-30, -27, 56, 50),
        labels=[(-23.0, 6.6, "西平台"), (-11.4, 11.6, "西低台"), (6.0, -11.2, "北低台"), (-23.0, -16.0, "西北低台"), (19.6, 14.6, "东南平台"), (-5.0, -11.6, "北铁网路"), (5.0, 17.0, "南铁网路"), (-5.0, 21.8, "南平台")],
        edge="M-2 -24H-6.5V-17.5H-3V-8",
        lead="满潮时，蛋筐在中央高台顶上，每颗蛋都要带着爬一面高墙。图上是高台四周常爬的六面墙，和几处跳跃。想练的话，先练 1 号，用得最多；再练 7 号和 8 号，一处是跳过去，一处是从高台远远跳下来。",
        players="Azu 和しょりお",
        extra="西低台到西北低台隔着的水面更宽，差不多有 7 号的一倍半，没见过有人单靠一跳过去。しょりお都是坐墨轨过去，Azu 有一次跳到半路借了墨轨。"),
}
