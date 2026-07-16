from fastapi import FastAPI

from src.hr_ijp_filter.routes import router

app = FastAPI()
app.include_router(router)
