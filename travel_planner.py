"""
旅游规划 Agent
结合 Ollama 开源大模型 + LangChain + 高德 MCP 服务
根据用户输入的城市和游玩天数，生成完整旅游规划
"""
import asyncio
import json
from typing import TypedDict, List, Optional
from mcp import ClientSession
from mcp.client.sse import sse_client
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

AMAP_URL = "https://mcp.amap.com/sse?key=dbfeeae62d10d26de5aaf7b8954be84d"
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "gemma4:e4b"

class TravelState(TypedDict):
    """旅游规划状态"""
    city: str
    days: int
    weather: str
    attractions: List[dict]
    daily_plan: List[dict]
    restaurants: List[dict]
    routes: List[dict]
    budget: str
    final_plan: str

async def get_weather_amap(city: str) -> dict:
    """调用高德天气API"""
    async with sse_client(AMAP_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                name="maps_weather",
                arguments={"city": city}
            )
            data = json.loads(result.content[0].text)
            if "forecasts" in data and len(data["forecasts"]) > 0:
                today = data["forecasts"][0]
                return {
                    "weather": today.get("dayweather", "未知"),
                    "temp": today.get("daytemp_float", "N/A"),
                    "wind": today.get("daywind", "未知")
                }
            return {"weather": "未知", "temp": "N/A", "wind": "未知"}

async def search_attractions_amap(city: str, keywords: str = "著名景点") -> List[dict]:
    """调用高德POI搜索API"""
    async with sse_client(AMAP_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                name="maps_text_search",
                arguments={"city": city, "keywords": keywords}
            )
            data = json.loads(result.content[0].text)
            pois = data.get("pois", [])
            return [
                {"name": poi.get("name", ""), "address": poi.get("address", ""), "type": poi.get("type", "")}
                for poi in pois[:10]
            ]

async def get_location_amap(address: str) -> Optional[str]:
    """获取地址经纬度"""
    async with sse_client(AMAP_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                name="maps_geo",
                arguments={"address": address}
            )
            data = json.loads(result.content[0].text)
            if "results" in data and len(data["results"]) > 0:
                return data["results"][0].get("location")
            return None

async def search_nearby_amap(location: str, keywords: str, radius: str = "2000") -> List[dict]:
    """周边搜索API"""
    async with sse_client(AMAP_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                name="maps_around_search",
                arguments={"location": location, "keywords": keywords, "radius": radius}
            )
            data = json.loads(result.content[0].text)
            pois = data.get("pois", [])
            return [
                {"name": poi.get("name", ""), "address": poi.get("address", "")}
                for poi in pois[:5]
            ]

async def plan_route_amap(origin: str, destination: str, city: str) -> dict:
    """驾车路径规划"""
    async with sse_client(AMAP_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            origin_loc = await get_location_amap(city + origin)
            dest_loc = await get_location_amap(city + destination)
            if not origin_loc or not dest_loc:
                return {"distance": "未知", "duration": "未知"}
            
            result = await session.call_tool(
                name="maps_direction_driving",
                arguments={"origin": origin_loc, "destination": dest_loc}
            )
            try:
                data = json.loads(result.content[0].text)
                route = data.get("route", {})
                paths = route.get("paths", [])
                if paths:
                    path = paths[0]
                    return {
                        "distance": path.get("distance", "未知"),
                        "duration": path.get("duration", "未知")
                    }
            except:
                pass
            return {"distance": "未知", "duration": "未知"}

def generate_plan_with_llm(city: str, days: int, weather: str, attractions: List[dict], 
                           restaurants: List[dict]) -> str:
    """使用 Ollama 大模型生成完整旅游规划"""
    llm = ChatOpenAI(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
        api_key="ollama",
        temperature=0.7,
        max_tokens=2000
    )
    
    attraction_names = [a["name"] for a in attractions[:8]]
    restaurant_names = [r["name"] for r in restaurants[:5]]
    
    system_prompt = f"""你是一个专业的旅游规划师，擅长为游客制定详细、有趣、实用的旅行计划。
请根据以下信息，为用户规划{city}的{days}日游行程。

当前天气信息：{weather}

当地著名景点：{', '.join(attraction_names)}

推荐餐厅：{', '.join(restaurant_names)}

请生成一份完整的旅游规划，包括：
1. 每日行程安排（上午、下午、晚上）
2. 各景点之间的交通建议
3. 餐饮推荐（早餐、午餐、晚餐）
4. 预算估算（按每人每天计算）
5. 注意事项和旅行小贴士

请用中文输出，格式要清晰美观。"""

    messages = [
        SystemMessage(content="你是一个专业的旅游规划师。"),
        HumanMessage(content=system_prompt)
    ]
    
    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as e:
        return f"生成规划时出错: {e}\n\n请手动参考以下信息规划行程：\n景点: {attraction_names}\n餐厅: {restaurant_names}"

async def plan_trip(city: str, days: int):
    """主函数：规划旅游行程"""
    print(f"\n{'='*60}")
    print(f"🌍 正在为您规划【{city}】{days}日游行程...")
    print(f"{'='*60}\n")
    
    # 步骤1: 获取天气信息
    print("📍 步骤1: 正在查询天气...")
    weather_info = await get_weather_amap(city)
    weather_str = f"{weather_info['weather']}, 温度{weather_info['temp']}°C, 风力{weather_info['wind']}级"
    print(f"   今日天气: {weather_str}\n")
    
    # 步骤2: 搜索景点
    print("📍 步骤2: 正在搜索热门景点...")
    attractions = await search_attractions_amap(city, "著名景点|公园|博物馆|历史遗迹")
    print(f"   已找到 {len(attractions)} 个热门景点\n")
    
    # 步骤3: 搜索美食
    print("📍 步骤3: 正在搜索推荐餐厅...")
    all_restaurants = []
    if attractions:
        first_location = await get_location_amap(city + attractions[0]["address"])
        if first_location:
            restaurants = await search_nearby_amap(first_location, "美食|餐厅", "3000")
            all_restaurants.extend(restaurants)
    print(f"   已找到 {len(all_restaurants)} 家餐厅\n")
    
    # 步骤4: 生成规划
    print("📍 步骤4: 正在生成智能行程规划...")
    print(f"{'='*60}\n")
    
    final_plan = generate_plan_with_llm(city, days, weather_str, attractions, all_restaurants)
    print(final_plan)
    
    print(f"\n{'='*60}")
    print("✨ 规划完成！祝您旅途愉快！")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    print("\n" + "="*50)
    print("       🏖️  智能旅游规划 Agent  🏖️")
    print("="*50)
    print("功能：结合 AI 大模型 + 高德地图 MCP 服务")
    print("      为您定制个性化旅游规划")
    print("="*50 + "\n")
    
    city = input("请输入目标城市（如 北京、上海、广州）: ").strip()
    days_input = input("请输入游玩天数（如 1、2、3）: ").strip()
    
    try:
        days = int(days_input) if days_input else 1
        if days < 1:
            days = 1
        elif days > 7:
            days = 7
            print("⚠️ 为了保证体验，最多规划7天，已为您调整为7天")
    except ValueError:
        days = 1
        print("⚠️ 输入天数无效，已默认设置为1天")
    
    asyncio.run(plan_trip(city, days))
