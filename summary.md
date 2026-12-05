# SmartFactory Assistant: Summary

## 1. Problem

Ek chhoti factory do tareeqon se paisa khoti hai:
- **Machines achanak kharab ho jati hain** (pehle se pata nahi chalta)
- **Defective products customers tak pohanch jate hain**

Supervisor ke paas sensor readings, product photos, maintenance notes aur SOP manual to hain, lekin **ek aisa tool nahi jo sab ko jod ke batae**.

## 2. Mission

Ek **SmartFactory Assistant** banana jo machine ka data, product ki photo aur maintenance note leke supervisor ko 4 sawalon ke jawab de:

1. **Abhi kya ho raha hai?**
2. **Aage kya kharabi ho sakti hai?**
3. **AI ne ye kyun socha?** (explainability)
4. **Ab kya karna chahiye?**

Final faisla hamesha **insaan (supervisor)** ka hoga, AI sirf decision support dega.

## 3. Solution

Ek connected system jisme 4 kaam hote hain:

| Kaam | Technique | Output |
|------|-----------|--------|
| Machine kab kharab hogi | ML + ANN (Logistic, Random Forest, Keras) | Failure probability + wajah |
| Product defective hai ya nahi | CNN (MobileNetV2) | OK / Defective + confidence + Grad-CAM heatmap |
| Note kitna urgent hai | TF-IDF + Logistic Regression | Low / Medium / High + machine ID + issue |
| SOP se kya karna hai | RAG (PDF search + LLM) | Jawab + source + page number |

**Phir:**
- **4 agents** (Vision, Predictive, Knowledge, Decision) JSON ke zariye aapas me baat karte hain
- **Decision Agent** recommendation deta hai: **STOP / INSPECT / CONTINUE**
- **SHAP aur Grad-CAM** batate hain AI ne ye kyun kaha
- Supervisor **APPROVE / REJECT / MODIFY** karta hai, faisla `decisions.csv` me save hota hai
- Sab kuch ek **Streamlit app** me, aur **PDF report** download hoti hai
- Models **MLflow** me track hote hain

**Ek line me:** *Data + photo + note + rulebook → AI recommendation + wajah → insaan ka final faisla.*
