from flask import Flask, request, jsonify, render_template
import base64
import os
import shutil
from io import BytesIO
import re
import zipfile

from .chroma_store import ChromaContentStore
from .config import DEFAULT_MODEL
from .semantic_chunker import semantic_chunk_text

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None


def get_tesseract_cmd():
    if not pytesseract:
        return None
    env_path = os.getenv('TESSERACT_CMD')
    if env_path:
        return env_path
    return shutil.which('tesseract')


def tesseract_available():
    cmd = get_tesseract_cmd()
    return bool(cmd and os.path.isfile(cmd))


def split_by_paragraph_title(text):
    lines = [line.strip() for line in text.splitlines()]
    paragraphs = []
    current = []
    title_pattern = re.compile(
        r'^(?:#{1,6}\s+|第[一二三四五六七八九十百千万0-9]+[章节篇部]|'
        r'[一二三四五六七八九十百千万]+、|\d+(?:\.\d+)*[、.．]\s*)'
    )
    for line in lines:
        if not line:
            if current:
                paragraphs.append('\n'.join(current))
                current = []
            continue
        if current and title_pattern.match(line):
            paragraphs.append('\n'.join(current))
            current = []
        current.append(line)
    if current:
        paragraphs.append('\n'.join(current))
    return paragraphs

try:
    import docx
except ImportError:
    docx = None

app = Flask(__name__)
content_store = ChromaContentStore()
MATCH_DISTANCE = float(os.getenv('CHROMA_MATCH_DISTANCE', '0.5'))
EXACT_MATCH_DISTANCE = float(os.getenv('CHROMA_EXACT_MATCH_DISTANCE', '0.1'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/knowledge')
def knowledge():
    return render_template('knowledge.html')

DEEPSEEK_API_URL = os.getenv('DEEPSEEK_API_URL', 'https://api.deepseek.com')
SILICON_API_URL = os.getenv('SILICONFLOW_API_BASE', 'https://api.siliconflow.cn/v1')

def ask_llm(text, context=''):
    deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')
    openai_api_key = os.getenv('OPENAI_API_KEY')
    siliconflow_api_key = os.getenv('SILICONFLOW_API_KEY')
    if deepseek_api_key:
        api_key = deepseek_api_key
        api_url = DEEPSEEK_API_URL
        model = os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')
    elif openai_api_key:
        api_key = openai_api_key
        api_url = os.getenv('OPENAI_API_BASE', 'https://api.openai.com/v1')
        model = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
    else:
        api_key = siliconflow_api_key
        api_url = SILICON_API_URL
        model = os.getenv('SILICON_MODEL', 'deepseek-ai/DeepSeek-V4-Flash')

    if not OpenAI:
        raise RuntimeError('未安装 openai 包，请执行：python -m pip install openai。')
    if not api_key:
        raise RuntimeError('未找到大模型配置，请设置 API Key')

    prompt = f'请根据以下用户内容直接给出准确、简洁的回答，不要展示分析过程：\n\n{text}'
    if context:
        prompt += f'\n\n可参考的知识库内容：\n{context}'

    response = OpenAI(api_key=api_key, base_url=api_url).chat.completions.create(
        model=model,
        messages=[
            {'role': 'system', 'content': '你是一个知识检索助手，只返回最终答案。'},
            {'role': 'user', 'content': prompt},
        ],
        max_tokens=1000,
        temperature=0.3,
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError('大模型没有返回有效结果。')
    return answer.strip()


@app.route('/analyze-image', methods=['POST'])
def analyze_image():
    uploaded_files = request.files.getlist('files')
    if not uploaded_files:
        return jsonify({'error': '请选择要分析的图片。'}), 400
    if len(uploaded_files) > 5:
        return jsonify({'error': '一次最多分析 5 张图片。'}), 400
    if not Image:
        return jsonify({'error': '未安装 Pillow，无法读取图片。请安装 pillow 后重试。'}), 500
    if not OpenAI:
        return jsonify({'error': '未安装 openai 包，无法调用图片理解模型。请安装 openai 后重试。'}), 500

    api_key = (
        os.getenv('VISION_API_KEY')
        or os.getenv('SILICONFLOW_API_KEY')
    )
    api_url = os.getenv('VISION_API_BASE') or SILICON_API_URL
    model = os.getenv('VISION_MODEL', 'deepseek-ai/DeepSeek-V4.1-Flash')
    if not api_key:
        return jsonify({'error': '未找到图片理解模型的 API Key，请设置 VISION_API_KEY。'}), 500

    message_content = [{
        'type': 'text',
        'text': (
            '请优先分析图片本身，并用中文整理成可编辑、适合加入个人知识库的内容。'
            '按“图片内容”和“内容理解”两个小标题组织：准确转写可见文字，概括图中对象、'
            '场景、表格或图表信息，并解释其主要含义。明确区分图片中可确认的事实与推断；'
            '看不清的内容请标明不确定，不要臆造。最后给出一段简洁、独立、适合保存的知识条目。'
        ),
    }]
    context = request.form.get('text', '').strip()
    if context:
        message_content.append({
            'type': 'text',
            'text': f'用户补充的背景（仅用于辅助理解，不应替代图片事实）：\n{context[:10000]}',
        })

    allowed_extensions = {'.png', '.jpg', '.jpeg', '.gif'}
    try:
        for uploaded_file in uploaded_files:
            filename = uploaded_file.filename or '未命名图片'
            extension = os.path.splitext(filename)[1].lower()
            if extension not in allowed_extensions:
                return jsonify({'error': f'不支持的图片格式：{filename}。请上传 PNG、JPG 或 GIF 图片。'}), 400
            image_bytes = uploaded_file.stream.read(10 * 1024 * 1024 + 1)
            if not image_bytes:
                return jsonify({'error': f'图片为空：{filename}。'}), 400
            if len(image_bytes) > 10 * 1024 * 1024:
                return jsonify({'error': f'图片超过 10 MB：{filename}。'}), 400
            try:
                image = Image.open(BytesIO(image_bytes)).convert('RGB')
            except Exception as exc:
                return jsonify({'error': f'无法读取图片 {filename}：{exc}'}), 400

            image_buffer = BytesIO()
            image.save(image_buffer, format='PNG')
            image_data = base64.b64encode(image_buffer.getvalue()).decode('ascii')
            message_content.extend([
                {'type': 'text', 'text': f'图片：{filename}'},
                {
                    'type': 'image_url',
                    'image_url': {'url': f'data:image/png;base64,{image_data}'},
                },
            ])

        response = OpenAI(api_key=api_key, base_url=api_url).chat.completions.create(
            model=model,
            messages=[
                {'role': 'system', 'content': '你是一个严谨的图片内容整理助手。'},
                {'role': 'user', 'content': message_content},
            ],
            max_tokens=2000,
            temperature=0.2,
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError('图片理解模型没有返回有效内容。')
        return jsonify({'content': content.strip()})
    except Exception as exc:
        return jsonify({'error': f'图片分析失败：{str(exc)}'}), 502


@app.route('/api/knowledge')
def knowledge_data():
    try:
        data = content_store.collection.get(
            include=['documents', 'metadatas'],
        )
        records = []
        for index, record_id in enumerate(data['ids']):
            metadata = data['metadatas'][index] or {}
            documents = data['documents'][index] or ''
            records.append({
                'id': record_id,
                'content': documents,
                'source': metadata.get('source', ''),
                'embedding_order': metadata.get('embedding_order', index),
                'start_sentence': metadata.get('start_sentence', 0),
                'end_sentence': metadata.get('end_sentence', 0),
            })
        records.sort(key=lambda record: (record['source'], record['embedding_order']))
        return jsonify(records)
    except Exception as exc:
        return jsonify({'error': f'读取 ChromaDB 失败：{str(exc)}'}), 500


@app.route('/api/knowledge/<record_id>', methods=['PUT', 'DELETE'])
def manage_knowledge_record(record_id):
    try:
        if request.method == 'DELETE':
            content_store.collection.delete(ids=[record_id])
            return jsonify({'message': '记录已从 ChromaDB 删除。'})

        data = request.get_json(silent=True) or {}
        content = data.get('content', '').strip()
        if not content:
            return jsonify({'error': '内容不能为空。'}), 400
        content_store.collection.update(ids=[record_id], documents=[content])
        return jsonify({'message': '记录已更新到 ChromaDB。'})
    except Exception as exc:
        return jsonify({'error': f'操作 ChromaDB 记录失败：{str(exc)}'}), 500

@app.route('/analyze', methods=['POST'])
def analyze():
    if request.content_type and request.content_type.startswith('multipart/form-data'):
        text = request.form.get('text', '').strip()
    else:
        data = request.get_json(silent=True) or {}
        text = data.get('text', '').strip()

    if not text and not request.files:
        return jsonify({'error': '请输入文本内容或上传文件后再提交。'}), 400
    if text and len(text) > 10000:
        return jsonify({'error': '输入内容超过 10000 个字符，请缩短。'}), 400

    # 处理上传文件
    uploaded_texts = []
    uploaded_paragraphs = []
    for uploaded_file in request.files.getlist('files'):
        filename = uploaded_file.filename.lower()
        if filename.endswith('.pdf') and PyPDF2:
            reader = PyPDF2.PdfReader(uploaded_file)
            page_texts = [page.extract_text() or '' for page in reader.pages]
            extracted_text = '\n\n'.join(page_texts)
            uploaded_texts.append(extracted_text)
            paragraphs = re.split(r'\n\s*\n+', extracted_text)
            uploaded_paragraphs.append((filename, paragraphs))
        elif filename.endswith('.docx') and docx:
            document = docx.Document(uploaded_file)
            paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
            doc_text = '\n\n'.join(paragraphs)
            uploaded_texts.append(doc_text)
            uploaded_paragraphs.append((filename, paragraphs))
        elif Image and filename.split('.')[-1] in {'png', 'jpg', 'jpeg', 'gif'}:
            if pytesseract and tesseract_available():
                try:
                    pytesseract.pytesseract.tesseract_cmd = get_tesseract_cmd()
                    image = Image.open(uploaded_file.stream).convert('RGB')
                    ocr_text = pytesseract.image_to_string(image, lang='chi_sim+eng')
                    ocr_text = ocr_text.strip()
                    if ocr_text:
                        uploaded_texts.append(ocr_text)
                    else:
                        uploaded_texts.append(f'[已上传图像：{uploaded_file.filename}，OCR 成功但未识别到文字]')
                except Exception as exc:
                    uploaded_texts.append(f'[已上传图像：{uploaded_file.filename}，OCR 失败：{str(exc)}]')
            else:
                uploaded_texts.append(
                    f'[已上传图像：{uploaded_file.filename}，当前未启用 OCR。请安装 pillow、pytesseract，并确保 tesseract 可执行。]'
                )
        else:
            uploaded_texts.append(f'[不支持的文件类型：{uploaded_file.filename}]')

    if uploaded_texts:
        text += '\n\n' + '\n\n'.join(uploaded_texts)

    try:
        uploaded_chunk_count = 0
        for source, paragraphs in uploaded_paragraphs:
            uploaded_chunk_count += content_store.save_paragraphs(paragraphs, source=source)

        matches = content_store.search(
            text,
            n_results=3,
            max_distance=MATCH_DISTANCE,
        )
        nearest_distance = float(matches[0]['distance']) if matches else None
        exact_match = (
            matches[0]
            if nearest_distance is not None and nearest_distance <= EXACT_MATCH_DISTANCE
            else None
        )
        if exact_match:
            output = exact_match['content']
            source = 'chroma'
        else:
            context = '\n\n'.join(
                f'参考资料 {index + 1}（相似度距离：{match["distance"]:.4f}）：\n{match["content"]}'
                for index, match in enumerate(matches[:5])
            )
            output = ask_llm(text, context=context)
            source = 'llm_with_chroma' if matches else 'llm'
        match_count = len(matches)
    except Exception as exc:
        return jsonify({'error': f'搜索失败：{str(exc)}'}), 500

    return jsonify({
        'output': output[:10000],
        'source': source,
        'save_content': output,
        'query': text,
        'match_count': match_count,
        'match_distances': [match['distance'] for match in matches],
        'match_distance_threshold': MATCH_DISTANCE,
        'exact_match_distance': EXACT_MATCH_DISTANCE,
        'uploaded_paragraph_count': uploaded_chunk_count,
    })


@app.route('/save-content', methods=['POST'])
def save_content():
    data = request.get_json(silent=True) or {}
    content = data.get('content', '').strip()
    if not content:
        return jsonify({'error': '请输入要保存的知识内容。'}), 400

    try:
        chunks = semantic_chunk_text(
            content,
            source=data.get('source', 'web-input'),
            model_name=os.getenv('CHROMA_EMBEDDING_MODEL', DEFAULT_MODEL),
        )
        saved_count = content_store.save_chunks(chunks)

        return jsonify({
            'message': f'已将 {saved_count} 个语义内容分块写入 ChromaDB。',
            'chunk_count': saved_count,
            'count': content_store.count(),
        })
    except Exception as exc:
        return jsonify({'error': f'保存到 ChromaDB 失败：{str(exc)}'}), 500


@app.route('/save-content-direct', methods=['POST'])
def save_content_direct():
    data = request.get_json(silent=True) or {}
    content = data.get('content', '').strip()
    if not content:
        return jsonify({'error': '请输入要保存的知识内容。'}), 400

    try:
        saved_count = content_store.save_raw(
            content,
            source=data.get('source', 'web-answer'),
        )
        return jsonify({
            'message': f'已将完整内容直接写入 ChromaDB。',
            'count': content_store.count(),
            'saved_count': saved_count,
        })
    except Exception as exc:
        return jsonify({'error': f'直接保存到 ChromaDB 失败：{str(exc)}'}), 500


@app.route('/save-uploaded-direct', methods=['POST'])
def save_uploaded_direct():
    uploaded_files = request.files.getlist('files')
    if not uploaded_files:
        return jsonify({'error': '请选择要保存的文件。'}), 400

    try:
        saved_count = 0
        for uploaded_file in uploaded_files:
            filename = uploaded_file.filename
            lower_filename = filename.lower()
            extracted_text = ''
            if lower_filename.endswith('.pdf') and PyPDF2:
                reader = PyPDF2.PdfReader(uploaded_file)
                extracted_text = '\n\n'.join(
                    page.extract_text() or '' for page in reader.pages
                )
            elif lower_filename.endswith('.docx') and docx:
                file_bytes = uploaded_file.read()
                if not zipfile.is_zipfile(BytesIO(file_bytes)):
                    raise ValueError(
                        f'{filename} 不是有效的 DOCX 文件。请上传 .docx，或将旧版 .doc 另存为 .docx。'
                    )
                document = docx.Document(BytesIO(file_bytes))
                extracted_text = '\n\n'.join(
                    paragraph.text for paragraph in document.paragraphs
                    if paragraph.text.strip()
                )
            elif lower_filename.endswith(('.txt', '.md')):
                extracted_text = uploaded_file.read().decode('utf-8-sig')
            elif Image and lower_filename.rsplit('.', 1)[-1] in {'png', 'jpg', 'jpeg', 'gif'}:
                if not pytesseract or not tesseract_available():
                    continue
                pytesseract.pytesseract.tesseract_cmd = get_tesseract_cmd()
                image = Image.open(uploaded_file.stream).convert('RGB')
                extracted_text = pytesseract.image_to_string(image, lang='chi_sim+eng')
            else:
                continue

            paragraphs = split_by_paragraph_title(extracted_text)
            saved_count += content_store.save_paragraphs(paragraphs, source=filename)

        if not saved_count:
            return jsonify({'error': '文件中没有识别到可保存的段落。'}), 400
        return jsonify({
            'message': f'已按段落标题直接保存 {saved_count} 个内容段落。',
            'paragraph_count': saved_count,
            'count': content_store.count(),
        })
    except Exception as exc:
        return jsonify({'error': f'直接保存文件失败：{str(exc)}'}), 500

