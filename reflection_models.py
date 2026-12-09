import numpy as np
from geometry import normalize


def lambert(n, l, v, p):
    return p['diffuse'] * np.maximum(n @ l, 0)


def phong(n, l, v, p):
    nl = n @ l
    r = 2*nl[:,None]*n-l
    spec = np.maximum(r@v,0)**p['shininess']
    return p['diffuse']*np.maximum(nl,0)+p['specular']*spec*(nl>0)


def oren_nayar(n, l, v, p):
    nl = np.clip(n@l,0,1)
    nv = np.clip(n@v,0,1)
    sigma2 = p['roughness']**2
    a = 1-0.5*sigma2/(sigma2+0.33)
    b = 0.45*sigma2/(sigma2+0.09)
    theta_l, theta_v = np.arccos(nl), np.arccos(nv)
    alpha, beta = np.maximum(theta_l,theta_v), np.minimum(theta_l,theta_v)
    lt = normalize(l-(n@l)[:,None]*n)
    vt = normalize(v-(n@v)[:,None]*n)
    azimuth = np.maximum(np.sum(lt*vt,axis=1),0)
    return p['diffuse']*nl*(a+b*azimuth*np.sin(alpha)*np.tan(np.minimum(beta,np.pi/2-1e-6)))


MODELS = {'lambert':lambert,'phong':phong,'oren_nayar':oren_nayar}


def shade(normals, light, view, model, material):
    n = normalize(normals)
    l = normalize(light['direction'])
    strength = MODELS[model](n,l,view,material)
    color = np.asarray(material['color'],float)/255
    illumination = np.asarray(light['color'],float)/255*light['intensity']
    # Зеркальная составляющая Фонга имеет цвет источника света.
    if model == 'phong':
        diffuse = lambert(n,l,view,material)
        rgb = material['ambient']*color + illumination*(diffuse[:,None]*color+(strength-diffuse)[:,None])
    else:
        rgb = material['ambient']*color + strength[:,None]*color*illumination
    return np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)
