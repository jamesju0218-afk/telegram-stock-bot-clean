import asyncio
import json
import re
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any
import requests
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes, CommandHandler
import logging
import openai
import tiktoken

# 로깅 설정
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class AIStockSummarizer:
    """OpenAI를 사용한 AI 주식 정보 요약기"""
    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model
        self.max_tokens_per_chunk = 3000  # 안전한 청크 크기
        self.encoding = tiktoken.encoding_for_model(model)
    
    def count_tokens(self, text: str) -> int:
        """텍스트의 토큰 수 계산"""
        return len(self.encoding.encode(text))
    
    def chunk_messages(self, messages: List[Dict], max_tokens: int = 3000) -> List[List[Dict]]:
        """메시지를 토큰 제한에 맞게 청크로 분할"""
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for message in messages:
            message_text = message['raw_message']
            message_tokens = self.count_tokens(message_text)
            
            # 단일 메시지가 너무 큰 경우 자르기
            if message_tokens > max_tokens:
                message_text = message_text[:max_tokens * 3]  # 대략적 자르기
                message_tokens = max_tokens
            
            # 현재 청크에 추가할 수 있는지 확인
            if current_tokens + message_tokens > max_tokens and current_chunk:
                chunks.append(current_chunk)
                current_chunk = []
                current_tokens = 0
            
            current_chunk.append({**message, 'raw_message': message_text})
            current_tokens += message_tokens
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def summarize_chunk(self, chunk: List[Dict]) -> str:
        """개별 청크 요약"""
        messages_text = "\n\n".join([
            f"[{msg['timestamp'][:16]}] {msg['raw_message']}"
            for msg in chunk
        ])
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": """당신은 전문 주식 애널리스트입니다. 
다음 규칙에 따라 주식/시황 정보를 요약해주세요:

1. 주요 종목별 동향을 파악하세요
2. 시장 전체 흐름을 분석하세요  
3. 중요한 뉴스나 이벤트를 식별하세요
4. 핵심 내용만 간결하게 정리하세요
5. 한국어로 답변하세요

형식:
## 📊 주요 종목 동향
- 종목명: 주요 변화사항

## 🌍 시장 전반
- 전체적인 시장 흐름

## 📰 주요 뉴스/이벤트
- 중요한 소식들"""
                    },
                    {
                        "role": "user",
                        "content": f"다음 주식 관련 정보들을 요약해주세요:\n\n{messages_text}"
                    }
                ],
                max_tokens=1000,
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"청크 요약 실패: {e}")
            return f"요약 실패: {str(e)}"
    
    def final_summary(self, chunk_summaries: List[str]) -> str:
        """최종 통합 요약"""
        combined_text = "\n\n".join([
            f"=== 요약 {i+1} ===\n{summary}"
            for i, summary in enumerate(chunk_summaries)
        ])
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": """당신은 전문 주식 애널리스트입니다.
여러 개의 부분 요약들을 하나의 완성된 보고서로 통합해주세요.

다음 구조로 작성하세요:

# 📈 AI 주식 시황 요약 보고서

## 🔍 핵심 요약 (3줄 요약)
가장 중요한 내용 3가지를 간단히

## 📊 주요 종목 분석
개별 종목별 핵심 동향 (상승/하락 이유 포함)

## 🌐 시장 전반 동향  
전체 시장의 흐름과 배경

## 📰 주요 이슈 및 뉴스
시장에 영향을 준 중요 뉴스나 이벤트

## 🎯 투자 관점
전문가 관점에서의 시장 해석

중복 제거하고 핵심만 담아 완성도 높은 보고서를 만들어주세요."""
                    },
                    {
                        "role": "user", 
                        "content": f"다음 부분 요약들을 통합하여 완성된 보고서를 작성해주세요:\n\n{combined_text}"
                    }
                ],
                max_tokens=1500,
                temperature=0.2
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"최종 요약 실패: {e}")
            return f"최종 요약 실패: {str(e)}"
    
    def summarize_stock_info(self, stock_infos: List[Dict]) -> str:
        """전체 주식 정보 요약 (청킹 + 계층적 요약)"""
        if not stock_infos:
            return "수집된 주식 정보가 없습니다."
        
        logger.info(f"AI 요약 시작: {len(stock_infos)}개 메시지")
        
        # 1단계: 메시지를 청크로 분할
        chunks = self.chunk_messages(stock_infos, self.max_tokens_per_chunk)
        logger.info(f"총 {len(chunks)}개 청크로 분할")
        
        # 2단계: 각 청크별 요약
        chunk_summaries = []
        for i, chunk in enumerate(chunks, 1):
            logger.info(f"청크 {i}/{len(chunks)} 요약 중...")
            summary = self.summarize_chunk(chunk)
            chunk_summaries.append(summary)
        
        # 3단계: 청크가 1개면 바로 반환, 여러 개면 통합 요약
        if len(chunk_summaries) == 1:
            final_result = chunk_summaries[0]
        else:
            logger.info("최종 통합 요약 생성 중...")
            final_result = self.final_summary(chunk_summaries)
        
        # 4단계: 메타 정보 추가
        header = f"""# 📈 AI 주식 시황 요약 보고서

**📅 수집 기간**: {stock_infos[0]['timestamp'][:10]} ~ {stock_infos[-1]['timestamp'][:10]}
**📊 분석 메시지**: {len(stock_infos)}개
**🤖 생성 시간**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**🔢 사용 토큰**: 약 {sum(self.count_tokens(msg['raw_message']) for msg in stock_infos):,}개

---

"""
        
        return header + final_result

class StockInfoProcessor:
    """주식 정보를 처리하고 요약하는 클래스"""
    
    def __init__(self):
        self.stock_data = []
        
    def extract_stock_info(self, message: str) -> Dict[str, Any]:
        """메시지에서 주식 정보 추출"""
        stock_info = {
            'timestamp': datetime.now().isoformat(),
            'raw_message': message,
            'stocks': [],
            'market_info': [],
            'summary': ''
        }
        
        # 주식 코드 패턴 (예: 삼성전자, 005930, AAPL 등)
        stock_patterns = [
            r'([A-Z]{1,6})\s*[\$]?(\d+[\.\,]?\d*)',  # 미국 주식
            r'(\d{6})\s*([가-힣]+)?\s*(\d+[\,]?\d+)',  # 한국 주식 (코드)
            r'([가-힣]{2,10})\s*(\d+[\,]?\d+)',  # 한국 주식 (회사명)
        ]
        
        # 시황 관련 패턴
        market_patterns = [
            r'(코스피|코스닥|나스닥|다우|S&P\s*500|러셀2000)\s*([+-]?\d+[\.\,]?\d*[%점]*)',
            r'(환율|달러|원달러|USD/KRW)\s*(\d+[\.\,]?\d*)',
            r'(금리|기준금리|연준|Fed)\s*([+-]?\d+[\.\,]?\d*[%]*)',
            r'(유가|WTI|브렌트|원유)\s*(\d+[\.\,]?\d*)',
            r'(금|골드|은|실버)\s*(\d+[\.\,]?\d*)'
        ]
        
        # 패턴 매칭으로 주식 정보 추출
        for pattern in stock_patterns:
            matches = re.finditer(pattern, message)
            for match in matches:
                stock_info['stocks'].append({
                    'symbol': match.group(1),
                    'matched_text': match.group(0),
                    'position': match.span()
                })
        
        # 시황 정보 추출
        for pattern in market_patterns:
            matches = re.finditer(pattern, message)
            for match in matches:
                stock_info['market_info'].append({
                    'indicator': match.group(1),
                    'value': match.group(2),
                    'matched_text': match.group(0)
                })
        
        return stock_info

class NotionClient:
    """Notion API 클라이언트"""
    
    def __init__(self, token: str, page_id: str):
        self.token = token
        self.page_id = page_id  # 상위 페이지 ID
        self.headers = {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json',
            'Notion-Version': '2022-06-28'
        }
    
    def create_page(self, title: str, content: str, stock_data: List[Dict]) -> bool:
        """Notion 페이지 생성 (일반 페이지로)"""
        url = 'https://api.notion.com/v1/pages'
        
        # 디버깅: 설정 정보 출력
        logger.info(f"Notion API 호출 - Parent Page ID: {self.page_id}")
        logger.info(f"Token 길이: {len(self.token)}")
        
        # 마크다운을 Notion 블록으로 변환
        content_blocks = self._markdown_to_blocks(content)
        
        # 페이지 데이터 구성 (일반 페이지)
        page_data = {
            'parent': {'page_id': self.page_id},  # 데이터베이스 대신 페이지
            'properties': {
                'title': {  # 일반 페이지의 제목
                    'title': [
                        {
                            'text': {
                                'content': title
                            }
                        }
                    ]
                }
            },
            'children': content_blocks
        }
        
        try:
            logger.info("Notion API 요청 시작...")
            response = requests.post(url, headers=self.headers, json=page_data)
            
            # 상세 오류 정보 출력
            logger.info(f"응답 상태 코드: {response.status_code}")
            if response.status_code != 200:
                logger.error(f"응답 내용: {response.text}")
            
            response.raise_for_status()
            logger.info(f"Notion 페이지 생성 성공: {response.json()['id']}")
            return True
        except requests.exceptions.RequestException as e:
            logger.error(f"Notion 페이지 생성 실패: {e}")
            if hasattr(e, 'response') and e.response:
                logger.error(f"상세 오류: {e.response.text}")
            return False
    
    def _markdown_to_blocks(self, content: str) -> List[Dict]:
        """마크다운 텍스트를 Notion 블록으로 변환"""
        blocks = []
        lines = content.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # 헤딩 처리
            if line.startswith('# '):
                blocks.append({
                    'object': 'block',
                    'type': 'heading_1',
                    'heading_1': {
                        'rich_text': [{'type': 'text', 'text': {'content': line[2:]}}]
                    }
                })
            elif line.startswith('## '):
                blocks.append({
                    'object': 'block',
                    'type': 'heading_2',
                    'heading_2': {
                        'rich_text': [{'type': 'text', 'text': {'content': line[3:]}}]
                    }
                })
            elif line.startswith('### '):
                blocks.append({
                    'object': 'block',
                    'type': 'heading_3',
                    'heading_3': {
                        'rich_text': [{'type': 'text', 'text': {'content': line[4:]}}]
                    }
                })
            elif line.startswith('- '):
                # 불릿 포인트
                text_content = line[2:]
                # **볼드** 처리
                rich_text = self._parse_bold_text(text_content)
                blocks.append({
                    'object': 'block',
                    'type': 'bulleted_list_item',
                    'bulleted_list_item': {
                        'rich_text': rich_text
                    }
                })
            elif line.startswith('**') and line.endswith('**'):
                # 볼드 단락
                blocks.append({
                    'object': 'block',
                    'type': 'paragraph',
                    'paragraph': {
                        'rich_text': [{'type': 'text', 'text': {'content': line[2:-2]}, 'annotations': {'bold': True}}]
                    }
                })
            else:
                # 일반 단락
                if line:
                    rich_text = self._parse_bold_text(line)
                    blocks.append({
                        'object': 'block',
                        'type': 'paragraph',
                        'paragraph': {
                            'rich_text': rich_text
                        }
                    })
        
        return blocks
    
    def _parse_bold_text(self, text: str) -> List[Dict]:
        """**볼드** 텍스트를 파싱"""
        rich_text = []
        parts = text.split('**')
        
        for i, part in enumerate(parts):
            if not part:
                continue
            if i % 2 == 1:  # 홀수 인덱스 = 볼드
                rich_text.append({
                    'type': 'text',
                    'text': {'content': part},
                    'annotations': {'bold': True}
                })
            else:  # 짝수 인덱스 = 일반
                rich_text.append({
                    'type': 'text',
                    'text': {'content': part}
                })
        
        return rich_text if rich_text else [{'type': 'text', 'text': {'content': text}}]

class TelegramStockBot:
    """텔레그램 봇 메인 클래스"""
    
    def __init__(self, telegram_token: str, notion_token: str, notion_page_id: str, 
                 openai_api_key: str, target_chat_ids: List[int] = None, save_to_file: bool = True):
        self.telegram_token = telegram_token
        self.processor = StockInfoProcessor()
        self.notion_client = NotionClient(notion_token, notion_page_id)
        self.ai_summarizer = AIStockSummarizer(openai_api_key)  # AI 요약기 추가
        self.target_chat_ids = target_chat_ids or []
        self.collected_messages = []
        self.last_summary_time = datetime.now()
        self.save_to_file = save_to_file
        self.data_file = "stock_messages.json"
        
        # 시작 시 저장된 데이터 로드
        if save_to_file:
            self.load_data()
        
    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """메시지 처리 핸들러"""
        message = update.message
        
        # 특정 채팅만 모니터링 (설정된 경우)
        if self.target_chat_ids and message.chat.id not in self.target_chat_ids:
            return
        
        # 텍스트 메시지만 처리
        if not message.text:
            return
        
        logger.info(f"메시지 수신: {message.chat.title or message.chat.first_name} - {message.text[:50]}...")
        
        # 주식 정보 추출
        stock_info = self.processor.extract_stock_info(message.text)
        
        # 주식 관련 정보가 있는 경우에만 수집
        if (stock_info['stocks'] or stock_info['market_info'] or 
            any(keyword in message.text.lower() for keyword in 
                ['주식', '코스피', '코스닥', '나스닥', '다우', '상승', '하락', '매수', '매도', 
                 '환율', '금리', '유가', '실적', '공시', '시황', '전망'])):
            stock_info['chat_info'] = {
                'chat_id': message.chat.id,
                'chat_title': message.chat.title or message.chat.first_name,
                'message_id': message.message_id
            }
            self.collected_messages.append(stock_info)
            
            # 파일에 저장 (봇 재시작해도 데이터 유지)
            if self.save_to_file:
                self.save_data()
                
            logger.info(f"정보 수집됨: {len(stock_info['stocks'])}개 종목, {len(stock_info['market_info'])}개 시황 (총 {len(self.collected_messages)}개 저장됨)")
            
            # 사용자에게 피드백
            await message.reply_text(
                f"✅ 주식/시황 정보가 수집되었습니다!\n"
                f"📊 개별주식: {len(stock_info['stocks'])}개\n"
                f"🌍 시황정보: {len(stock_info['market_info'])}개\n"
                f"📝 총 수집된 메시지: {len(self.collected_messages)}개\n"
                f"🔄 다음 업로드까지: {max(0, 15 - len(self.collected_messages))}개"
            )
        
        # 명령어 처리
        if message.text.startswith('/upload'):
            await self.process_and_upload()
            await message.reply_text("📤 수동 업로드를 실행했습니다!")
        elif message.text.startswith('/status'):
            await message.reply_text(
                f"📊 현재 상태:\n"
                f"• 수집된 메시지: {len(self.collected_messages)}개\n"
                f"• 마지막 업로드: {self.last_summary_time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"• 다음 자동 업로드: {max(0, 15 - len(self.collected_messages))}개 메시지"
            )
        elif message.text.startswith('/clear'):
            self.collected_messages = []
            if self.save_to_file:
                self.save_data()
            await message.reply_text("🗑️ 수집된 데이터를 모두 삭제했습니다.")
        
        # 15개마다 요약 및 업로드
        if len(self.collected_messages) >= 15 and self.collected_messages:
            await self.process_and_upload()
            await message.reply_text("🎉 15개 메시지 수집 완료! AI 요약 업로드 중...")
    
    async def process_and_upload(self):
        """수집된 정보를 처리하고 Notion에 업로드"""
        if not self.collected_messages:
            return
        
        logger.info(f"AI 요약 및 업로드 시작: {len(self.collected_messages)}개 메시지")
        
        # AI 요약 생성
        try:
            ai_summary = self.ai_summarizer.summarize_stock_info(self.collected_messages)
            title = f"AI 주식 요약 - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        except Exception as e:
            logger.error(f"AI 요약 실패, 기본 요약 사용: {e}")
            ai_summary = f"AI 요약 실패: {str(e)}"
            title = f"주식 정보 수집 - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        # Notion에 업로드
        success = self.notion_client.create_page(title, ai_summary, self.collected_messages)
        
        if success:
            logger.info("Notion 업로드 완료")
            # 성공 시 수집된 메시지 초기화
            self.collected_messages = []
            self.last_summary_time = datetime.now()
            if self.save_to_file:
                self.save_data()
        else:
            logger.error("Notion 업로드 실패")
    
    def save_data(self):
        """데이터를 파일에 저장"""
        try:
            data = {
                'collected_messages': self.collected_messages,
                'last_summary_time': self.last_summary_time.isoformat()
            }
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.debug("데이터 파일 저장 완료")
        except Exception as e:
            logger.error(f"데이터 저장 실패: {e}")
    
    def load_data(self):
        """파일에서 데이터 로드"""
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.collected_messages = data.get('collected_messages', [])
                self.last_summary_time = datetime.fromisoformat(
                    data.get('last_summary_time', datetime.now().isoformat())
                )
            logger.info(f"저장된 데이터 로드: {len(self.collected_messages)}개 메시지")
        except FileNotFoundError:
            logger.info("저장된 데이터 파일이 없습니다. 새로 시작합니다.")
        except Exception as e:
            logger.error(f"데이터 로드 실패: {e}")
    
    async def upload_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """수동 업로드 명령어"""
        if not self.collected_messages:
            await update.message.reply_text("📭 업로드할 데이터가 없습니다.")
            return
            
        await self.process_and_upload()
        await update.message.reply_text("📤 수동 업로드가 완료되었습니다!")
    
    async def status_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """상태 확인 명령어"""
        await update.message.reply_text(
            f"📊 봇 상태:\n"
            f"• 수집된 메시지: {len(self.collected_messages)}개\n"
            f"• 마지막 업로드: {self.last_summary_time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"• 다음 자동 업로드까지: {max(0, 15 - len(self.collected_messages))}개 메시지\n"
            f"• 데이터 파일 저장: {'활성화' if self.save_to_file else '비활성화'}\n"
            f"• AI 요약: {'활성화' if hasattr(self, 'ai_summarizer') else '비활성화'}\n\n"
            f"💡 사용 가능한 명령어:\n"
            f"/upload - 수동 업로드\n"
            f"/status - 현재 상태\n"
            f"/clear - 데이터 초기화\n\n"
            f"🚀 운영 모드: 메시지 15개마다 자동 AI 요약!"
        )
    
    async def clear_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """데이터 초기화 명령어"""
        count = len(self.collected_messages)
        self.collected_messages = []
        if self.save_to_file:
            self.save_data()
        await update.message.reply_text(f"🗑️ {count}개의 수집된 데이터를 모두 삭제했습니다.")
    
    def run(self):
        """봇 실행"""
        # 텔레그램 봇 애플리케이션 생성
        application = Application.builder().token(self.telegram_token).build()
        
        # 메시지 핸들러 등록
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))
        
        # 명령어 핸들러 등록
        application.add_handler(CommandHandler("upload", self.upload_command))
        application.add_handler(CommandHandler("status", self.status_command))
        application.add_handler(CommandHandler("clear", self.clear_command))
        
        logger.info("텔레그램 주식 봇 시작...")
        logger.info(f"봇 토큰: {self.telegram_token[:10]}...")
        
        # 봇 실행
        application.run_polling()

# 설정 및 실행 예시
if __name__ == "__main__":
    # 환경변수에서 설정값 로드 (GitHub에 노출 안됨!)
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
    NOTION_TOKEN = os.getenv("NOTION_TOKEN") 
    NOTION_PAGE_ID = os.getenv("NOTION_PAGE_ID")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    # 필수 환경변수 체크
    if not all([TELEGRAM_BOT_TOKEN, NOTION_TOKEN, NOTION_PAGE_ID, OPENAI_API_KEY]):
        print("❌ 필수 환경변수가 설정되지 않았습니다!")
        print("필요한 변수: TELEGRAM_BOT_TOKEN, NOTION_TOKEN, NOTION_PAGE_ID, OPENAI_API_KEY")
        exit(1)
    
    print("✅ 환경변수 로드 완료")
    
    # 봇 생성 및 실행
    bot = TelegramStockBot(
        telegram_token=TELEGRAM_BOT_TOKEN,
        notion_token=NOTION_TOKEN,
        notion_page_id=NOTION_PAGE_ID,
        openai_api_key=OPENAI_API_KEY,
        target_chat_ids=[]
    )
    
    try:
        print("🤖 봇 시작...")
        bot.run()
    except KeyboardInterrupt:
        print("👋 봇 종료")
    except Exception as e:
        print(f"❌ 오류: {e}")
        exit(1)