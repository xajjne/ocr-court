# OCR судебных документов РФ

Программа распознает текст на сканах PDF и фотографиях судебных актов. OpenCV исправляет перекос и перспективу, PDFium преобразует страницы PDF в изображения, а PaddleOCR находит и читает строки на русском языке. Программа выделяет шапку суда, вводную, описательно-мотивировочную и резолютивную части, подписи и штампы. Ссылки на статьи УК и УПК сверяются со справочником. Обработка документов идет локально.

## Установка на Windows

Установи [Python 3.12 x64](https://www.python.org/downloads/windows/). Открой PowerShell в папке проекта и выполни команды.

~~~powershell
Set-Location 'D:\Stud\ocr-court'
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Если проект находится в другой папке, подставь свой путь в первой команде. Веса OCR лежат в папке models. Активация окружения не требуется.

## Запуск на своем скане

Создай папку input и положи туда свой файл. В примере это moi-skan.jpg. Для PDF, PNG или TIFF подставь имя своего файла вместе с расширением.

~~~powershell
New-Item -ItemType Directory -Path .\input -Force
~~~

~~~powershell
.\ocr-court.cmd read ".\input\moi-skan.jpg" -o ".\runs\moi-skan" --normalize --debug-images
~~~

Результат появится в папке runs/moi-skan.

- document.txt содержит распознанный текст.
- document.json содержит блоки, координаты строк и найденные ссылки на статьи.
- images/ содержит нормализованные страницы и исходные страницы с цветной разметкой.

## Проверка на готовом примере

~~~powershell
.\ocr-court.cmd read ".\data\samples\images\350-0-photo.jpg" -o ".\runs\demo" --normalize --debug-images
~~~

В data/samples лежат синтетические учебные страницы с имитацией дефектов. В data/public лежат фрагменты опубликованных судебных актов. Результаты проверки описаны в [RESULTS.md](RESULTS.md).

