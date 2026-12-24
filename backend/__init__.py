import warnings

# trafilatura при загрузке ищет прокси SOCKS и предупреждает, что его нет: сервису он не нужен
warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
