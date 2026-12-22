<div align="center">

# 🏙️ A web service for forecasting the price of cars.
### 
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Random Forest](https://img.shields.io/badge/Random%20Forest-228B22)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?logoColor=black)
![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-017CEE?logo=apacheairflow&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker%20Compose-2496ED?logo=docker&logoColor=white)
![Nginx](https://img.shields.io/badge/Nginx-009639?logo=nginx&logoColor=white)
![A/B Testing](https://img.shields.io/badge/A%2FB%20Testing-8B5CF6)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

**Студент:** Маликов Нурдаулет  
**Тема:** Воспроизводимый ML-проект в Git  
**Специальность:** Прикладная статистика и Data Science  
**Проверил(а):** Тихонова О. А.  
**Репозиторий:** [MalikovNurdaulet/MLOps](https://github.com/MalikovNurdaulet/MLOps)

</div>

## Цель проекта
Веб-сервис прогнозирования стоимости подержанных автомобилей на основе машинного обучения.

## Основные задачи
- PostgreSQL
- Random Forest и CatBoost
- FastAPI
- Apache Airflow
- Docker Compose
- Nginx
- A/B-тестирование
- GitHub Actions

## 1. Функциональность

- Каталог из PostgreSQL: марка, год выпуска, тип топлива и трансмиссия.
- Ввод пробега и проверка допустимых комбинаций характеристик.
- Прогноз цены через FastAPI и веб-интерфейс.
- Обучение и сравнение Random Forest и CatBoost.
- Переобучение моделей по DAG в Airflow.
- Логирование прогнозов, обратной связи и результатов экспериментов.
- Поддержка A/A и A/B-тестирования с отдельным дашбордом.

Текущая версия оценивает автомобиль по марке и характеристикам, без отдельного признака модели или комплектации. Прогноз — оценка в единицах цены исходного датасета, а не гарантированная цена продажи.

### Датасет

файл `db/data.csv`, содержащий **4 340 наблюдений и 6 столбцов**. Количество строк подтверждено в PostgreSQL (таблица `cars`).


| Столбец | Описание |
|---|---|
| `brand` | Марка автомобиля |
| `year` | Год выпуска |
| `km_driven` | Пробег, км |
| `fuel` | Тип топлива |
| `transmission` | Тип трансмиссии |
| `price` | Целевая переменная — цена автомобиля |

Задача — регрессия по пяти признакам. Цены сохранены в исходной шкале.

## 2. Стек технологий

| Компонент | Технология |
|---|---|
| Язык и зависимости | Python 3.12, uv |
| Машинное обучение | pandas, scikit-learn, CatBoost, joblib |
| Статистика | NumPy, SciPy |
| API и валидация | FastAPI, Pydantic |
| Веб-интерфейс | HTML, CSS, JavaScript |
| База данных | PostgreSQL 17, psycopg |
| Оркестрация | Apache Airflow |
| Развёртывание | Docker Compose, Docker Hub, Nginx, HTTPS |

## 3. Архитектура

- PostgreSQL хранит каталог автомобилей, прогнозы и запросы экспериментов. 
- Airflow запускает обучение, ML-артефакты сохраняются в отдельном Docker volume, FastAPI использует модели для предсказания цены.
- Nginx обеспечивает доступ к сервису через домен и HTTPS.

## 4. Обучение моделей

1. Загрузка данных из таблицы `cars` и удаление дубликатов.
2. Разделение на обучающую и тестовую выборки по группам одинаковых признаков (`GroupShuffleSplit`, test_size=0.2).
3. Обучение Random Forest (One-Hot Encoding) и CatBoost.
4. Оценка качества моделей по MAE, RMSE и R²; сравнение с медианным baseline.
5. Сохранение моделей, метрик и версии в ML-артефакт.

Результаты offline-сравнения от 22.12.2026 (средняя абсолютная ошибка по 550 уникальным конфигурациям автомобиля):

| Модель | MAE |
|---|---:|
| A — Random Forest | 141 920,37 |
| B — CatBoost | 122 599,25 |

Величина MAE у модели B ниже на **13,61%**. Парная разница B − A: −19 321,12; bootstrap 95% CI: [−28 386,17; −11 013,33]. Это offline-результаты, не доказательство превосходства в онлайн-эксперименте.

## 5. A/A и A/B-тестирование

Единица рандомизации — посетитель с UUID в cookie. SHA-256 от идентификатора посетителя и соли эксперимента закрепляет группу A или B с целевым распределением 50/50. На время эксперимента фиксируется версия моделей.

| Режим | Группа A | Группа B |
|---|---|---|
| A/A — техническая проверка | Random Forest | Random Forest |
| A/B — сравнение моделей | Random Forest | CatBoost |

Основная метрика — MAE по посетителям, предоставившим фактическую стоимость. Дополнительно отслеживаются распределение групп (биномиальный тест SRM), доля обратной связи, ошибки сервиса и p95 latency.

**Дизайн эксперимента:**

- Уровень значимости: 5%; целевая мощность: 80%.
- Целевое снижение MAE: 5%; расчётная выборка — 10 575 посетителей с обратной связью на группу.
- A/A-калибровка на исторических данных: 53 ложноположительных результата из 1 000 симуляций (5,3%), ожидаемый интервал — 37–64. Проверка пройдена.
- A/B-анализ проводится после заранее установленной даты: тест Уэлча, bootstrap 95% CI, проверка практической значимости и защитных метрик (p95 latency не более 120% контрольной, рост доли серверных ошибок не более 1 п.п.).

**Статус на 22.12.2026:** запущен A/A-эксперимент `carprice_aa_v2`; пока идет сбор трафика до 05.01.2027
- Онлайн-решение о выборе лучшей модели пока не принято. Недостаток обратной связи и возможное смещение ответивших пользователей учитываются при интерпретации.

## 6. Структура проекта

```text
CarPrice-MLOps/
├── airflow/              # Dockerfile для Airflow
├── dags/                 # DAG train_model
├── db/                   # data.csv, init.sql, ab.sql, ab_v2.sql
├── nginx/                # default.conf
├── service/              # Dockerfile, API и веб-интерфейс
├── training/             # bootstrap, обучение, дизайн эксперимента
├── docker-compose.yml
├── .env
└── README.md
```

Файл `.env` содержит локальные настройки и не должен публиковаться вместе с секретами.

## 7. Запуск на VPS

Требования: Docker Engine, Docker Compose и файлы проекта с исходным датасетом и конфигурацией. Python устанавливается в Docker-образе, зависимости управляются через uv (без pip). Docker Desktop на macOS не требуется.

В корне проекта настройте `.env` (POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD и параметры сервиса). Для чистого развёртывания с готовыми образами пример основных параметров:

```dotenv
POSTGRES_DB=carprice
POSTGRES_USER=carprice
POSTGRES_PASSWORD= *****
CARPRICE_IMAGE=malikovnurdaulet/carprice:v1.0.0
AIRFLOW_IMAGE=malikovnurdaulet/carprice-airflow:v1.0.0
MODEL_DIR=/models
API_PORT=8002
AIRFLOW_PORT=8082
PUBLIC_PORT=8083
APP_ROOT_PATH=/projects/CarPrice
AB_EXPERIMENT_ID=
```

На чистой базе эксперимент оставляют выключенным, пока не подготовлены его manifest и снимок моделей; для существующего развёртывания сохраняют действующий `.env` и volumes. Для HTTPS можно использовать `AB_COOKIE_SECURE=true`. При отдельном запуске без префикса задают пустой `APP_ROOT_PATH`.

```bash
docker compose config -q
docker compose pull
docker compose up -d --no-build
docker compose ps -a
```

Bootstrap выполняет первоначальную подготовку моделей и штатно завершается с кодом 0. Инициализация SQL и загрузка CSV выполняются при создании новой базы; существующий PostgreSQL volume не нужно удалять.

Проверка API и публичного маршрута:

```bash
curl http://127.0.0.1:8002/health
curl -s -o /dev/null -w "%{http_code}\n" \
  https://nurdauletmalikov.com/projects/CarPrice/
```

На VPS UI обслуживается через Nginx по HTTPS; внутренние порты 8002 (API), 8082 (Airflow) и 8083 (Nginx контейнера) привязаны к localhost.

## 8. API

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/health` | Проверка базы и загруженной модели |
| GET | `/catalog` | Допустимые комбинации характеристик |
| POST | `/predict` | Оценка стоимости |
| POST | `/feedback` | Фактическая стоимость автомобиля |
| GET | `/ab/stats` | Результаты эксперимента |
| GET | `/ab` | Дашборд эксперимента |

Пример запроса:

```json
{
  "brand": "Audi",
  "year": 2018,
  "km_driven": 80000,
  "fuel": "Diesel",
  "transmission": "Automatic"
}
```

FastAPI возвращает оценку цены, ID прогноза, назначенную группу, обслуживающую модель и её версию.

## 9. Docker Hub

- [CarPrice — v1.0.0](https://hub.docker.com/r/malikovnurdaulet/carprice/tags)
- [CarPrice Airflow — v1.0.0](https://hub.docker.com/r/malikovnurdaulet/carprice-airflow/tags)

Образы опубликованы для linux/amd64. Docker Compose использует их для запуска сервиса на VPS без повторной локальной сборки. Для запуска также нужны файлы проекта, исходный датасет, настройки и постоянные volumes.

---

Учебный проект по MLOps. Nurdaulet Malikov, 2026.
