# Supervisor + LangGraph ReAct + MCP + Ollama (стриминг, трейс, история)

## Установка
pip install -r requirements.txt
ollama pull llama3.1   # или укажите модель через переменную OLLAMA_MODEL

## Запуск
python orchestrator_supervised.py

## Команды
- tools     — показать доступные инструменты агентов
- refresh   — перечитать инструменты из MCP и пересобрать агентов
- history   — вывести сохраненную историю текущего thread_id
- new <id>  — переключиться на новый thread_id (история пойдёт отдельно)
- exit      — выход

## Примеры запросов
- сложи 12 и 30
- умножь 6 на 7
- прочитай файл note.txt
- запиши в файл note.txt строку Привет, мир!
