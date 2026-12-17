// CPU-only CPython 3.12 experiment. Does not read pickles or change the hash function.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>

static PyObject *payload(PyObject *, PyObject *args) {
    PyObject *parent,*tokens,*extra;
    if (!PyArg_ParseTuple(args,"OOO",&parent,&tokens,&extra)) return nullptr;
#if PY_VERSION_HEX < 0x030C0000 || PY_VERSION_HEX >= 0x030D0000
    Py_RETURN_NONE;
#endif
    constexpr size_t n = 2304;
    if (extra != Py_None || !PyBytes_CheckExact(parent) || PyBytes_GET_SIZE(parent)!=32 ||
        !PyObject_CheckBuffer(tokens)) Py_RETURN_NONE;
    Py_buffer view{};
    if (PyObject_GetBuffer(tokens,&view,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS)!=0)
        return nullptr;
    if (view.len!=4*n || view.ndim!=1 || view.itemsize!=4 || !view.format ||
        std::strcmp(view.format,"i")!=0) {
        PyBuffer_Release(&view);
        Py_RETURN_NONE;
    }
    uint8_t bytes[64+5*n]={0x80,5,0x95};
    uint8_t *p=bytes+11;
    *p++=0x43; *p++=32;
    std::memcpy(p,PyBytes_AS_STRING(parent),32); p+=32;
    *p++=0x94; *p++=0x28;
    const auto *ids=static_cast<const uint8_t*>(view.buf);
    for (size_t j=0;j<n;++j) {
        uint32_t v;
        std::memcpy(&v,ids+4*j,4);
        if (v>=248320) {
            PyBuffer_Release(&view);
            Py_RETURN_NONE;
        }
        if (v<256) {
            *p++=0x4b; *p++=uint8_t(v);
        } else if (v<65536) {
            *p++=0x4d; *p++=uint8_t(v); *p++=uint8_t(v>>8);
        } else {
            *p++=0x4a; *p++=uint8_t(v); *p++=uint8_t(v>>8);
            *p++=uint8_t(v>>16); *p++=0;
        }
    }
    PyBuffer_Release(&view);
    for (uint8_t op: "\x74\x94\x4e\x87\x94\x2e") {
        if (op) *p++=op;
    }
    auto size=static_cast<uint64_t>(p-bytes-11);
    for (int i=0;i<8;++i) bytes[3+i]=uint8_t(size>>(i*8));
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(bytes),p-bytes);
}

static PyMethodDef methods[]={{"payload",payload,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
static PyModuleDef mod={PyModuleDef_HEAD_INIT,"payload15",nullptr,-1,methods};
PyMODINIT_FUNC PyInit_payload15() {return PyModule_Create(&mod);}
