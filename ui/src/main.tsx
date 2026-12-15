import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css';

if (/Windows/i.test(navigator.userAgent) || /Win/i.test(navigator.platform ?? '')) {
  document.documentElement.classList.add('platform-windows');
}

ReactDOM.createRoot(document.getElementById('root')!).render(<App />);
