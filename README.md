# GD-MCP-travel_assistant
智能旅游规划 Agent - 结合 Ollama + LangChain + 高德 MCP 服务

## 功能特性

- 🌤️ 天气查询 - 获取目标城市实时天气
- 🏞️ 景点搜索 - 搜索热门景点和旅游目的地
- 🍜 餐饮推荐 - 周边美食推荐
- 🚗 路线规划 - 智能交通路线规划
- 🤖 AI 规划 - 使用 Ollama 大模型生成个性化行程

## 技术栈

- **Ollama** - 本地大语言模型 (gemma4:e4b)
- **LangChain** - LLM 对话框架
- **高德 MCP 服务** - 地图、天气、POI 搜索

## 依赖安装

```bash
pip install langchain-openai langgraph mcp
```

## 运行方式

```bash
conda activate py310
python travel_planner.py
```

## 输入

- 目标城市（如：北京、上海、广州）
- 游玩天数（1-7天）

## 输出

- 每日行程安排
- 交通路线建议
- 餐饮推荐
- 预算估算
- 旅行注意事项
