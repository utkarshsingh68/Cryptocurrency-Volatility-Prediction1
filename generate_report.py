from fpdf import FPDF
import pandas as pd
import os

class PDF(FPDF):
    def header(self):
        # Logo
        # self.image('logo.png', 10, 8, 33)
        # Arial bold 15
        self.set_font('Arial', 'B', 15)
        # Move to the right
        self.cell(80)
        # Title
        self.cell(30, 10, 'Cryptocurrency Volatility Prediction', 0, 0, 'C')
        # Line break
        self.ln(20)

    def footer(self):
        # Position at 1.5 cm from bottom
        self.set_y(-15)
        # Arial italic 8
        self.set_font('Arial', 'I', 8)
        # Page number
        self.cell(0, 10, 'Page ' + str(self.page_no()) + '/{nb}', 0, 0, 'C')

    def chapter_title(self, num, label):
        # Arial 12
        self.set_font('Arial', '', 12)
        # Background color
        self.set_fill_color(200, 220, 255)
        # Title
        self.cell(0, 6, 'Section %d : %s' % (num, label), 0, 1, 'L', 1)
        # Line break
        self.ln(4)

    def chapter_body(self, body):
        # Times 12
        self.set_font('Times', '', 12)
        # Output justified text
        self.multi_cell(0, 5, body)
        # Line break
        self.ln()

    def add_image_centered(self, image_path, width=150):
        if os.path.exists(image_path):
            self.image(image_path, x=(210-width)/2, w=width)
            self.ln(5)
        else:
            self.set_font('Arial', 'I', 10)
            self.cell(0, 10, f"Image not found: {image_path}", 0, 1)

def generate_report():
    pdf = PDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    
    # 1. Introduction
    pdf.chapter_title(1, 'Project Overview')
    intro_text = (
        "This project aims to predict the volatility of cryptocurrencies using machine learning techniques. "
        "Volatility is a key measure of risk in financial markets, and accurately forecasting it can help "
        "traders and investors make better decisions. We utilized historical OHLC (Open, High, Low, Close) "
        "data, volume, and market capitalization to engineer features and train predictive models."
    )
    pdf.chapter_body(intro_text)
    
    # 2. Data Analysis
    pdf.chapter_title(2, 'Exploratory Data Analysis')
    pdf.chapter_body("Below is the price history of the analyzed cryptocurrencies and the distribution of volatility.")
    
    pdf.add_image_centered('results/price_history.png', width=170)
    pdf.add_image_centered('results/volatility_distribution.png', width=140)
    
    pdf.add_page()
    
    # 3. Model Performance
    pdf.chapter_title(3, 'Model Performance')
    pdf.chapter_body("We trained Random Forest and XGBoost models. The performance metrics are summarized below:")
    
    # Load results
    results_path = 'results/model_comparison.csv'
    if os.path.exists(results_path):
        df = pd.read_csv(results_path)
        
        # Table Header
        pdf.set_font('Arial', 'B', 10)
        col_width = 40
        pdf.cell(col_width, 10, 'Model', 1)
        pdf.cell(col_width, 10, 'RMSE', 1)
        pdf.cell(col_width, 10, 'MAE', 1)
        pdf.cell(col_width, 10, 'R2 Score', 1)
        pdf.ln()
        
        # Table Rows
        pdf.set_font('Arial', '', 10)
        for index, row in df.iterrows():
            pdf.cell(col_width, 10, str(row.iloc[0]), 1) # Assuming first col is index/model name in CSV or we need to handle index
            pdf.cell(col_width, 10, f"{row['RMSE']:.4f}", 1)
            pdf.cell(col_width, 10, f"{row['MAE']:.4f}", 1)
            pdf.cell(col_width, 10, f"{row['R2']:.4f}", 1)
            pdf.ln()
    else:
        pdf.chapter_body("Model comparison results not found.")
        
    pdf.ln(10)
    pdf.chapter_body("Prediction visualizations for the Random Forest model:")
    pdf.add_image_centered('results/random_forest_predictions.png', width=170)
    
    pdf.add_page()
    
    # 4. Feature Importance
    pdf.chapter_title(4, 'Feature Importance')
    pdf.chapter_body("The following features were identified as most important by the Random Forest model:")
    pdf.add_image_centered('results/random_forest_importance.png', width=170)
    
    # 5. Conclusion
    pdf.chapter_title(5, 'Conclusion')
    conclusion_text = (
        "The models demonstrated the ability to capture volatility trends, though there is room for improvement "
        "in the R-squared score. The Random Forest model showed slightly better performance in terms of RMSE compared "
        "to XGBoost. Key drivers of volatility included historical volatility lags and moving averages of absolute returns. "
        "Future work could involve hyperparameter tuning and incorporating sentiment analysis data."
    )
    pdf.chapter_body(conclusion_text)
    
    output_path = 'Final_Report.pdf'
    pdf.output(output_path, 'F')
    print(f"Report generated successfully: {output_path}")

if __name__ == "__main__":
    generate_report()
