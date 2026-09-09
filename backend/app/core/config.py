from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_artifacts_path: str = "artifacts/"
    log_level: str = "INFO"
    allowed_origins: list[str] = ["*"]

    class Config:
        env_file = ".env"


settings = Settings()
