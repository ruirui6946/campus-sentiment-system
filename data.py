import sqlite3
import random
import datetime
import os
import joblib
import jieba
from datetime import timedelta

# === 配置区域 ===
DB_NAME = 'database.db'
MODEL_PATH = 'models/sentiment_nb.pkl'


# === 1. 初始化数据库 ===
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # 确保表存在
    c.execute('''CREATE TABLE IF NOT EXISTS posts
                 (
                     id
                     INTEGER
                     PRIMARY
                     KEY
                     AUTOINCREMENT,
                     content
                     TEXT
                     NOT
                     NULL,
                     source
                     TEXT,
                     sentiment_label
                     INTEGER,
                     publish_time
                     TIMESTAMP
                 )''')
    conn.commit()
    conn.close()


# === 2. 加载情感模型 (可选) ===
# 如果有训练好的模型，生成的文本会自动打上准确标签；如果没有，则使用预设逻辑
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("✅ 情感模型加载成功，生成的数据将具备智能情感标签")
except:
    print("⚠️ 未找到模型文件，将使用随机情感标签")


def predict_sentiment(text):
    if model:
        try:
            words = " ".join(jieba.cut(text))
            return int(model.predict([words])[0])
        except:
            return 0
    return 0


# === 3. 核心功能：高级仿真数据生成器 ===
class MockDataGenerator:
    def __init__(self):
        self.conn = sqlite3.connect(DB_NAME)

    def save_data(self, content, source, pub_time):
        """将生成的数据写入数据库"""
        cursor = self.conn.cursor()

        # 简单去重
        cursor.execute("SELECT id FROM posts WHERE content = ?", (content,))
        if cursor.fetchone(): return

        # 情感判定：优先使用模型预测
        label = predict_sentiment(content)

        try:
            cursor.execute('INSERT INTO posts (content, source, sentiment_label, publish_time) VALUES (?, ?, ?, ?)',
                           (content, source, label, pub_time))
            self.conn.commit()
        except Exception as e:
            print(f"   [写入错误] {e}")

    # --- 核心算法：生成符合大学生作息的时间 ---
    def generate_human_time(self, days_ago=0):
        """
        生成一个符合真实校园活跃度的时间戳。
        逻辑：深夜(0-6点)极少，上课时间(8-11, 14-17)中等，午休和晚间(19-23)爆发。
        """
        base_date = datetime.datetime.now() - timedelta(days=days_ago)

        # 0点到23点的概率权重 (数字越大，该小时生成数据的概率越高)
        hour_weights = {
            0: 2, 1: 1, 2: 0, 3: 0, 4: 0, 5: 1,  # 深夜：几乎没人
            6: 5, 7: 10, 8: 20, 9: 15, 10: 15, 11: 30,  # 上午
            12: 60, 13: 40,  # 午休小高峰
            14: 20, 15: 20, 16: 30, 17: 50,  # 下午
            18: 60, 19: 80, 20: 90, 21: 100, 22: 90, 23: 50  # 晚间大爆发
        }

        # 依权重随机选择小时
        hour = random.choices(list(hour_weights.keys()), weights=list(hour_weights.values()), k=1)[0]

        # 分钟秒数随机
        minute = random.randint(0, 59)
        second = random.randint(0, 59)

        return base_date.replace(hour=hour, minute=minute, second=second, microsecond=0)

    def run(self, total_count=200):
        print(f"\n🧪 正在生成 {total_count} 条高保真数据...")
        print("   (算法已应用：模拟深夜静默与晚间活跃模式)")

        # === 语料库：混合多种风格 ===

        # A. 校园集市风 (交易/求助/避雷)
        market_templates = [
            ("【出闲置】毕业出{item}，九成新，{price}元，{loc}自取。", 1),
            ("【求购】有没有同学出{item}？考研急用，价格好说。", 0),
            ("【转租】{loc}附近单间转租，{price}一个月，限女生。", 0),
            ("【拼车】明天{time}去机场，差一人，已有3人。", 0),
            ("【失物招领】在{loc}捡到一张校园卡，名字叫李XX。", 1),
            ("【捞人】刚刚在{loc}跑步的那个穿白衣服的小哥哥，求联系方式！", 1),
            ("【避雷】大家千万别去{loc}的那家店，太坑了，服务态度极差。", -1),
            ("收一本二手的{book}，有的私聊我。", 0),
            ("出{item}，买来一直吃灰，{price}出，可小刀。", 1)
        ]

        # B. 社交媒体风 (情感/生活/吐槽)
        social_templates = [
            ("厦门大学的{scenery}真的太美了，随手一拍就是大片！爱了爱了。", 1),
            ("今天在{loc}复习，效率很高，开心！", 1),
            ("食堂的{food}也太好吃了，强烈推荐！便宜又大碗。", 1),
            ("最近压力好大，{course}太难了，头发都要掉光了。", -1),
            ("有没有一起约{activity}的？不想一个人去了。", 0),
            ("吐槽一下教务系统，选课简直是噩梦，一直崩。", -1),
            ("白城沙滩的夕阳真的是治愈一切不开心。", 1),
            ("终于把论文写完了，奖励自己一顿{food}！", 1),
            ("学校的网速真的无语，打游戏一直掉线。", -1)
        ]

        # 动态词库
        items = ["电动车", "显示器", "Ipad", "吉他", "电磁炉", "宿舍神器", "蓝牙耳机"]
        books = ["高数", "大英", "雅思真题", "C++ Prime", "考研政治"]
        locs = ["三家村", "芙蓉隧道", "图书馆", "南光餐厅", "勤业餐厅", "上弦场", "公寓楼下"]
        sceneries = ["芙蓉湖", "嘉庚楼", "上弦场", "白城沙滩", "情人谷"]
        foods = ["沙茶面", "手撕鸡", "麻辣烫", "烧仙草", "瓦罐汤"]
        courses = ["高数", "模电", "数据结构", "毛概", "大物"]
        activities = ["夜跑", "看电影", "打羽毛球", "图书馆自习", "剧本杀"]
        prices = ["50", "100", "500", "800", "20"]
        times = ["早上8点", "下午2点", "晚上"]

        count = 0

        # 模拟生成过去 3 天的数据 (今天、昨天、前天)
        # 这样图表会有完整的趋势线
        for days_ago in range(2, -1, -1):
            # 将总数分配到每天，今天的数据稍微多一点
            if days_ago == 0:
                daily_count = int(total_count * 0.4)
            else:
                daily_count = int(total_count * 0.3)

            for _ in range(daily_count):
                # 1. 生成时间
                pub_time = self.generate_human_time(days_ago)

                # 2. 随机选择来源和模板
                if random.random() < 0.6:
                    # 60% 概率是校园集市
                    source = "校园集市小程序"
                    tmpl, hint_label = random.choice(market_templates)
                    content = tmpl.format(
                        item=random.choice(items), price=random.choice(prices),
                        loc=random.choice(locs), time=random.choice(times),
                        book=random.choice(books)
                    )
                else:
                    # 40% 概率是其他平台
                    source = random.choice(["新浪微博", "表白墙", "Bilibili", "小红书"])
                    tmpl, hint_label = random.choice(social_templates)
                    content = tmpl.format(
                        scenery=random.choice(sceneries), loc=random.choice(locs),
                        food=random.choice(foods), course=random.choice(courses),
                        activity=random.choice(activities)
                    )

                self.save_data(content, source, pub_time)
                count += 1
                if count % 50 == 0:
                    print(f"   ...已生成 {count} 条")

        print(f"\n✅ 任务完成！共生成 {count} 条数据。")
        print("👉 请运行 app.py，刷新网页查看【24小时舆情热度】图表，曲线应呈现'晚间高峰'特征。")

    def close(self):
        self.conn.close()


if __name__ == "__main__":
    init_db()

    print("=" * 40)
    print("   舆情系统 - 智能数据仿真器")
    print("=" * 40)

    try:
        num = input("请输入要生成的数据量 (建议 300 以展示趋势): ")
        count = int(num) if num.isdigit() else 300

        generator = MockDataGenerator()
        generator.run(count)
        generator.close()

    except KeyboardInterrupt:
        print("\n已停止。")