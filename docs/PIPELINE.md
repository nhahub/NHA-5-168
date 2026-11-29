# AI Document Classification & Routing System — Pipeline

خطوات تنفيذ المشروع من أول الريبو لحد الـ Deployment على AWS.

**الفريق:** أحمد محمود مصطفى عبدالكريم، عبدالرحمن محمد عز
**الريبو:** https://github.com/nhahub/NHA-5-168
**الداتا:** [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) — الملف `aa_dataset-tickets-multi-lang-5-2-50-version.csv`، الإنجليزي فقط (ترخيص CC BY-NC 4.0، لا يُرفع على الريبو)

---

## نظرة عامة

```
CSV ──► تنضيف وتقسيم ──► Baseline (TF-IDF) ─────────┐
                      Transformer من الصفر ─────────┼──► MLflow ──► أحسن موديل ──► predict()
                      DistilBERT (pre-trained) ─────┘                                │
                                                                              ▼
مستخدم ──► API Gateway ──► Lambda ──► SageMaker Serverless Endpoint ──► النوع + أول 3 أقسام
```

- **المهمة 1:** تصنيف نوع المستند (عمود `type`: Incident / Request / Problem / Change)
- **المهمة 2:** التوجيه للقسم (عمود `queue`)
- **الـ input:** `subject + body` — عمود `answer` لا يُستخدم

---

## المرحلة 0: التجهيز

| # | الخطوة | الناتج | تم |
|---|---|---|---|
| 0.1 | ملف `LICENSE` (MIT) على الريبو | ريبو قانوني | ✅ |
| 0.2 | رفع الهيكل: README، `.gitignore`، `requirements.txt`، `config.yaml` | ريبو جاهز | ✅ |
| 0.3 | كل عضو يعمل branch باسمه ويشتغل بـ Pull Requests | شغل الفريق منظم | ✅ |
| 0.4 | ساعة AWS: فتح الحساب + Budget alert + bucket فاضي + التأكد إن SageMaker بيفتح | مفيش مفاجآت في الآخر | ☐ |

## المرحلة 1: الداتا (اللابتوب)

| # | الخطوة | الناتج | تم |
|---|---|---|---|
| 1.1 | تحميل ملف الداتا | `data/raw/` | ✅ |
| 1.2 | فلترة الإنجليزي (`language == "en"`) | حوالي 16 ألف تذكرة | ✅ |
| 1.3 | EDA: توزيع `type` و`queue`، أطوال النصوص | notebook + رسومات | ✅ |
| 1.4 | دمج `subject + body` في عمود `text`، وحذف عمود `answer` | النص النهائي | ✅ |
| 1.5 | تنضيف النص وحذف المكرر | داتا نضيفة | ✅ |
| 1.6 | تقسيم 70/15/15 **group split** بالعائلات (DEC-10، DEC-13) | `train/validation/test.parquet` | ✅ |

## المرحلة 2: الـ Baseline (اللابتوب)

| # | الخطوة | الناتج | تم |
|---|---|---|---|
| 2.1 | TF-IDF (unigrams + bigrams) | features | ✅ |
| 2.2 | Logistic Regression و Linear SVM على `type` | أرقام النوع | ✅ |
| 2.3 | نفس الموديلين على `queue` | أرقام القسم | ✅ |
| 2.4 | تسجيل كل تجربة في MLflow محلي | أول جدول مقارنة | ✅ |

## المرحلة 3: Transformer مبني من الصفر (اللابتوب)

| # | الخطوة | الناتج | تم |
|---|---|---|---|
| 3.1 | BPE tokenizer نكتبه بإيدينا، يتعلم من train بس (حوالي 8,000 token) | tokenizer محفوظ | ☐ |
| 3.2 | الموديل: embeddings + sinusoidal positional encoding + multi-head self-attention مكتوبة بإيدينا + encoder blocks + mean pooling + classification head | Transformer encoder | ☐ |
| 3.3 | التدريب على `type` و `queue` (من غير weights وبـ balanced)، و early stopping على validation macro F1 | موديلين | ☐ |
| 3.4 | tests: الـ tokenizer (encode ثم decode يرجّع نفس النص)، والـ attention مقارنة بـ `nn.MultiheadAttention` | ثقة في الكود | ☐ |
| 3.5 | تسجيل كل تجربة في MLflow ومقارنتها بالـ baseline | مستويين من 3 (DEC-15) | ☐ |

## المرحلة 4: Transformer متدرب مسبقاً — DistilBERT (Colab)

| # | الخطوة | الناتج | تم |
|---|---|---|---|
| 4.1 | `train_transformer.py`: Fine-tuning لـ DistilBERT على `queue` | موديل متدرّب | ☐ |
| 4.2 | نفس الموديل على `type` | موديل النوع | ☐ |
| 4.3 | تسجيل النتايج في MLflow | مقارنة المستويات التلاتة (DEC-15) | ☐ |

## المرحلة 5: التقييم والاختيار (اللابتوب)

| # | الخطوة | الناتج | تم |
|---|---|---|---|
| 5.1 | Accuracy + Macro F1 + Top-3 accuracy على الـ test | الأرقام النهائية | ☐ |
| 5.2 | Confusion matrix وتحليل الأقسام المتداخلة | قسم التحليل في التقرير | ☐ |
| 5.3 | تجربة دمج الأقسام المتداخلة ومقارنتها بالنسخة الأصلية | قرار عدد الأقسام | ☐ |
| 5.4 | اختيار الموديل وتسجيله في MLflow Model Registry | موديل معتمد | ☐ |
| 5.5 | `predict.py`: دالة ترجّع النوع + أول 3 أقسام + الثقة | الموديل متغلّف | ☐ |

## المرحلة 6: AWS والـ Deployment

| # | الخطوة | خدمة AWS | تم |
|---|---|---|---|
| 6.1 | رفع الداتا والموديل | S3 | ☐ |
| 6.2 | تدريبة نهائية واحدة مسجّلة على السحابة | SageMaker Training + MLflow | ☐ |
| 6.3 | نشر الموديل | SageMaker Serverless Endpoint | ☐ |
| 6.4 | دالة تستقبل الطلب وتكلم الـ endpoint | Lambda | ☐ |
| 6.5 | لينك REST عام | API Gateway | ☐ |
| 6.6 | logs وعدد الطلبات وزمن الرد | CloudWatch | ☐ |

## المرحلة 7: التسليم

| # | الخطوة | الناتج | تم |
|---|---|---|---|
| 7.1 | رسمة المعمارية | `docs/architecture.md` | ☐ |
| 7.2 | README نهائي بطريقة التشغيل والنتايج | الريبو كامل | ☐ |
| 7.3 | التقرير + الـ limitations + Future Work | المستند | ☐ |
| 7.4 | ديمو: إيميل يتبعت للينك ويرجع القسم | العرض | ☐ |
| 7.5 | مسح الـ endpoint بعد المناقشة | الرصيد محفوظ | ☐ |

---

## الجدول الزمني

| الأسبوع | المراحل |
|---|---|
| 1 | 0 و 1 |
| 2 | 2 و 3 |
| 3 | 4 و 5 |
| 4 | 6 |
| 5 | 7 |

## نطاق الـ MLOps

| جوه المشروع | بره المشروع (Future Work) |
|---|---|
| Git + branches + Pull Requests | إعادة تدريب أوتوماتيك |
| `config.yaml` واحد لكل الإعدادات | كشف الـ data drift |
| سكريبت تدريب يتعاد تشغيله بنفس النتيجة | Feature store |
| MLflow: تتبع التجارب + Model Registry | Kubernetes |
| موديل متغلّف في دالة `predict()` | SageMaker Pipelines كاملة |
| Endpoint منشور + API | A/B testing |
| CloudWatch: logs وعدد الطلبات | |
| (اختياري) GitHub Actions تشغّل tests مع كل push | |

## ملاحظات مهمة

- **الداتا synthetic:** تُذكر في التقرير كـ limitation.
- **سقف الدقة في `queue`:** مشاريع سابقة على نفس الداتا وصلت حوالي 65-70% بسبب تداخل أربع أقسام (Technical Support، IT Support، Product Support، Customer Service). لذلك نقيس Macro F1 و Top-3 accuracy جنب الـ accuracy.
- **حذف المكرر قبل التقسيم + group split:** عشان نفس التذكرة أو صياغة تانية منها متبقاش في الـ train والـ test (59% leakage مع split عشوائي، و 1.5% مع الـ group split).
- **التكلفة على AWS:** Budget alert من أول يوم، قفل الـ notebook بعد كل جلسة، واستخدام Serverless Inference بدل endpoint شغال دايماً.
- **حد الـ GPU:** لو الحساب الجديد حده صفر في الـ Training Jobs، يُطلب زيادة quota بدري أو يتم التدريب على Colab ورفع الموديل على S3.

## تجهيزات تسهّل النقل لـ AWS

1. كل المسارات في `config.yaml` (تتغير لـ `s3://...` في سطر واحد).
2. التدريب في سكريبت `train.py` بياخد arguments، مش notebook بس.
3. دالة `predict()` مستقلة عن كود التدريب.
