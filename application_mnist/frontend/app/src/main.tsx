import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import ConceptLab from './ConceptLab';
import ArsPage from './ArsPage';
import './styles.css';

ReactDOM.createRoot(document.getElementById('root')!).render(<React.StrictMode>{window.location.pathname.replace(/\/$/, '') === '/concepts' ? <ConceptLab /> : window.location.pathname.replace(/\/$/, '') === '/ars' ? <ArsPage /> : <App />}</React.StrictMode>);
