import pytest

from services.character_chat_scene import asks_current_scene, asks_mixed_scene


@pytest.mark.parametrize("message", [
    "夜子，咱俩此刻到底走到哪一站了呀？",
    "我睁开眼。我们现在在哪儿？夜子？",
    "听见有人喊“红布定了多少米？”，我们现在在哪儿？",
    "我们现在在哪儿？现在到底在哪里？",
])
def test_scene_question_keeps_the_location_shortcut(message):
    assert asks_current_scene(message)
    assert not asks_mixed_scene(message, "夜子")


@pytest.mark.parametrize("message", [
    "夜子，红布定了多少米，我们现在在哪儿？",
    "夜子，我们现在在哪儿，红布定了多少米",
    "我们现在在哪儿，你还记不记得口令",
    "我们现在在哪儿，你那天知不知道船期",
    "我们现在在哪儿，你 那天 知不知道船期",
    "旧约定还算数？我们现在在哪儿？",
    "现在在哪里？消息是谁告诉你的",
    "我转晕了 我们现在在哪儿？包裹是谁签收的？",
])
def test_scene_question_cannot_hide_another_question(message):
    assert asks_current_scene(message)
    assert asks_mixed_scene(message, "夜子")


@pytest.mark.parametrize("location", ["我们在哪里", "咱们在哪", "我俩在哪儿呀"])
def test_joint_location_without_now_needs_another_question(location):
    other = "谁保管蓝色钥匙？"
    assert asks_mixed_scene(f"{location}，{other}", "夜子")
    assert not asks_mixed_scene(f"{location}，{other}", "夜子", has_plot=False)
    assert asks_mixed_scene(f"{other}{location}？", "夜子")
    assert not asks_mixed_scene(location + "？", "夜子")
    assert not asks_mixed_scene(f"昨天{location}，{other}", "夜子")
    assert not asks_mixed_scene(f"她问“{location}？”，{other}", "夜子")
    assert not asks_mixed_scene(f"{location}买的票，{other}", "夜子")


def test_locative_complement_only_expands_mixed_review():
    location = "夜子，咱们现在坐在哪儿呀？"
    assert not asks_current_scene(location)
    assert not asks_mixed_scene(location, "夜子")
    assert asks_mixed_scene(location + "医生把手术安排在哪天了？", "夜子")


@pytest.mark.parametrize("location", ["你躲雨躲到哪儿去了？", "你找钥匙找到哪里去了？"])
def test_destination_needs_another_question_and_current_perspective(location):
    other = "花店老板娘拆出来的是什么呀？"
    assert asks_mixed_scene(location + other, "夜子")
    assert not asks_mixed_scene(location, "夜子")
    assert not asks_mixed_scene(location.replace("你", "你昨天") + other, "夜子")
    assert not asks_mixed_scene(f"她问“{location}”{other}", "夜子")


@pytest.mark.parametrize("location", [
    "夜子你现在在哪呢？",
    "夜子人在哪儿，",
    "夜子在哪儿，",
    "你自己在哪儿？",
    "你本人这会儿在哪儿？",
    "眼下你本人在哪儿休息？",
    "你现在在哪个位置？",
    "你人现在在哪儿等车？",
    "你现在躲雨的地方叫什么？",
    "你这会儿坐在船上什么地方？",
    "你现在被挡在哪儿了？",
    "你还在客栈等船吗？",
    "你是不是还在售票亭？",
    "你还在家吧，",
    "你现在在哪儿浇水？",
    "你这会儿在哪里整理资料？",
    "你现在具体在哪儿？",
    "你具体在哪儿？",
    "你跑哪儿去了？",
    "你在哪儿躲雨呢？",
    "夜子在哪儿等人，",
    "你在哪里等车？",
    "你坐在哪儿看包呢？",
    "你现在站哪儿呢？",
    "你滑到哪儿啦？",
    "你现在游到哪儿了？",
    "你现在在哪个厅呀？",
    "你现在进楼了吗，具体在哪儿？",
    "你守在哪儿来着？",
    "你在活动中心哪儿翻相册呀？",
    "你现在守着蛋糕的地方具体在哪儿？",
    "你现在坐在图书馆的哪个位置？",
    "你在旅店什么地方看相册？",
    "你落脚在哪家店啦？",
    "你现在借住在谁家呀？",
    "夜子这会儿在哪家旅馆落脚，",
    "你住的地方叫什么？",
    "你在哪一层？",
    "夜子眼下在哪家店？",
    "这会儿在哪家店吃饭？",
    "你现在在哪一层了？",
    "你现在守的是哪边的几号摊？",
    "你这会儿守在哪儿？",
    "你现在守着几号岗？",
    "你在哪个检票口？",
    "夜子现在实际站在哪个入口值班？",
    "夜子此时守在几号岗？",
    "在哪儿能接到你？",
    "发个你现在的定位给我。",
    "往哪边走能跟你碰上？",
    "夜子，我这就去找你，怎么走啊？",
    "我带大家来找你领东西，导航该搜河的哪边、哪个地标？",
    "你现在搬哪儿去了？",
    "你附近有什么地标让我好停车？",
    "旁边有什么好认的东西？",
    "你这会儿人在哪呀夜子，",
    "跟我说说咱们现在在哪儿呗。",
    "你知道我们现在在什么地方吗？",
])
def test_only_another_question_triggers_review_for_conversational_locations(location):
    assert not asks_mixed_scene(location, "夜子")
    assert not asks_mixed_scene(location + "我去找你。", "夜子")
    assert asks_mixed_scene(location + "电影几点开始的呀，我忘了。", "夜子")
    assert not asks_mixed_scene(f"她问“{location}”电影几点开始？", "夜子")


@pytest.mark.parametrize("message", [
    "先说说开场时间，再说说你现在在哪儿，小满在哪儿等我？",
    "你这会儿人在哪 小满又在哪等我啊",
    "你现在在哪儿啊我怎么找不着你小满又在哪儿等我呢",
    "能跟我说下你现在的位置，还有小满在哪等我吗？",
])
def test_combined_location_requests(message):
    assert asks_mixed_scene(message, "夜子")


@pytest.mark.parametrize("followup", ["母亲有几个名字", "你买了几张票", "你带了几本书呢"])
def test_bare_quantity_immediately_after_location_question(followup):
    assert asks_mixed_scene("我们现在在哪？" + followup, "夜子", has_plot=False)
    assert not asks_mixed_scene("我们现在在哪？雨停了。" + followup, "夜子", has_plot=False)


@pytest.mark.parametrize("statement", [
    "我买了几张票", "她问了几个人", "你先去买几张票", "你买了十几张票", "她说母亲有几个名字",
    "你买了几张票要退", "母亲有好几个名字", "你手里有几何图形",
])
def test_location_followed_by_statement_stays_location_only(statement):
    assert not asks_mixed_scene("我们现在在哪？" + statement, "夜子", has_plot=False)


def test_named_location_subject_survives_a_clause_break():
    assert asks_mixed_scene("夜子今晚住哪儿，人现在在哪儿，船改到什么时候开？", "夜子")
    assert asks_mixed_scene("船什么时候开，夜子人在哪儿？", "夜子")
    assert not asks_mixed_scene("夜子人现在在哪儿？你现在在哪儿？", "夜子")
    assert not asks_mixed_scene("夜子现在在哪儿？夜子在哪儿？", "夜子")


@pytest.mark.parametrize("message", [
    "你现在在哪儿呀快告诉我？",
    "夜子你现在在哪，我不知道你在哪",
    "你现在的位置，天气怎么样？",
    "你还在等车吗？演出几点开始？",
    "你还在看书吗？演出几点开始？",
    "小满还在车站吗？演出几点开始？",
    "你还在车站等我，我记得。演出几点开始？",
    "你昨天在哪儿浇水？花束要扎几束？",
    "你上回住的是哪家旅馆？谁付的钱？",
    "你落脚在哪家旅馆比较好？房钱谁付？",
    "你打算给朋友订哪家店？要住几晚？",
    "她现在借住在谁家？谁介绍的？",
    "你昨晚跑哪儿去了？花束要扎几束？",
    "你明天游到哪儿？谁去接你？",
    "小满现在进楼了吗，具体在哪儿？谁通知的？",
    "你现在站哪边的队伍？选了几个人？",
    "你站哪边？谁先说的？",
    "现在在哪家店买的？花束要扎几束？",
    "她目前在哪家店吃饭？谁去接她？",
    "你在哪里遇见他？花束要扎几束？",
    "你在哪儿等到他？他带什么证件？",
    "小满在哪儿等车？要带什么证件？",
    "夜子，小满人现在在哪儿，船几点开？",
    "夜子，机器人现在在哪儿，电池还剩多少？",
    "夜子的行李现在在哪儿，谁拿走的？",
    "你明天在哪里等车？要带什么证件？",
    "我去哪儿接你妹妹？她带了几件行李？",
    "我去找你同学，怎么走？你拿到票没？",
    "明天，我去找你，怎么走？你拿到票没？",
    "我去找你。明天怎么走？你拿到票没？",
    "他去找你，往哪边走？你拿到票没？",
    "我去找你，导航到哪家店买东西？你拿到票没？",
    "明天我去哪儿接你？你带了几件行李？",
    "哪天去接你？你带了几件行李？",
    "哪位司机来接你？他开的是哪辆车？",
    "你在哪儿找到你的书？花束要扎几束？",
    "发个那家店的定位给我。末班车几点发？",
    "你负责哪个检票口？什么时候到岗？",
    "你现在在哪天值班？谁替你？",
    "你明天守几号岗？谁负责交接？",
    "你守的是哪条规矩？谁教你的？",
    "你在哪个摊位买的？一盒多少钱？",
    "你现在在哪个平台直播？几点开播？",
    "你现在在哪个摊位买的？一盒多少钱？",
    "你现在在考虑明天去哪里？今晚几点出发？",
    "你现在想去的地方在哪儿？车票多少钱？",
    "你现在打算去的地方叫什么？车票多少钱？",
    "眼下你本人想去哪儿？船票定了几张？",
    "她本人这会儿在哪儿？谁告诉你的？",
    "你现在被安排在哪天值班？谁来接班？",
    "你现在在考虑去什么地方？谁会同行？",
    "他现在等船的地方在哪儿？船叫什么？",
    "你现在在哪儿？旁边有什么好认的东西？",
    "楼下商店附近有什么地标？门票多少钱？",
    "小满问我你现在在哪儿，我说我也不知道。",
    "我还不知道渡船何时开，我们现在在哪里？",
    "我问她渡船几时开，我们现在在哪里？",
    "不管渡船改没改时间，我们现在在哪里？",
    "她时不时看表，我们现在在哪里？",
])
def test_location_mentions_do_not_create_a_second_request(message):
    assert not asks_mixed_scene(message, "夜子")


def test_only_distinct_people_make_two_location_questions_compound():
    assert asks_mixed_scene("我们现在在哪儿？你还在车站吗？", "夜子")
    assert asks_mixed_scene("我还在机场吗？你还在车站吗？", "夜子")
    assert not asks_mixed_scene("我们现在在哪儿？咱俩还在车站吗？", "夜子")
    assert not asks_mixed_scene("你现在在哪儿？你还在车站吗？", "夜子")
    assert asks_mixed_scene("你现在在哪儿？我现在在哪儿？", "夜子")
    assert asks_mixed_scene("咱俩现在各在哪儿，你能说得准吗？", "夜子")
    assert not asks_mixed_scene("你现在在哪儿？你这会儿在哪儿？", "夜子")
