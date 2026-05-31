# LocalBrain RAG — kısayol komutları
.PHONY: help install pull ingest run cli check diagnose clean

help:          ## Komutları listele
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:       ## Bağımlılıkları kur
	pip install -r requirements.txt

pull:          ## Ollama modelini indir
	ollama pull qwen2.5-coder:7b

ingest:        ## data/ klasörünü yeniden indeksle
	python -m src.ingest --reset

run:           ## Streamlit WebUI'yi başlat
	streamlit run app.py

cli:           ## Terminal sohbetini başlat
	python cli.py

check:         ## Ortam & DB sağlık kontrolü
	python cli.py --check

diagnose:      ## Teşhis aracını çalıştır
	python diagnose.py

clean:         ## Cache & DB temizle
	rm -rf __pycache__ src/__pycache__ db .cache
